"""Exploratory Data Analysis for Spotter Freight Rate Assessment (Phase 1)."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import REPORTS_DIR, TARGET_COL
from src.data import load_all_data

EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles between two lat/lon pairs."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def summarize_basic(
    datasets: dict[str, pd.DataFrame], lines: list[str]
) -> None:
    """Record shapes, dtypes, missing values, and duplicate counts."""
    lines.append("=== 1. SHAPES, TYPES, MISSING VALUES, DUPLICATES ===")
    for name, df in datasets.items():
        lines.append(f"\n[{name}] shape={df.shape}")
        lines.append(f"Date range: {df['date'].min()} to {df['date'].max()}" if "date" in df else "No date")
        lines.append(f"Exact duplicate rows: {int(df.duplicated().sum())}")
        if "load_id" in df.columns:
            lines.append(f"Duplicate load_id: {int(df['load_id'].duplicated().sum())}")
        feature_cols = [c for c in df.columns if c not in ("load_id", TARGET_COL, "predicted_rate")]
        if feature_cols:
            lines.append(
                f"Duplicate rows ignoring load_id/target: {int(df.duplicated(subset=feature_cols).sum())}"
            )
        missing = df.isna().sum()
        missing = missing[missing > 0]
        if missing.empty:
            lines.append("Missing values: none")
        else:
            lines.append("Missing values:")
            for col, cnt in missing.items():
                lines.append(f"  {col}: {int(cnt)} ({cnt / len(df) * 100:.2f}%)")
        lines.append("Dtypes:")
        for col, dt in df.dtypes.items():
            lines.append(f"  {col}: {dt}")


def analyze_weights(
    train: pd.DataFrame, val: pd.DataFrame, reports_dir: Path, lines: list[str]
) -> None:
    """Check negative weights and compare |negative| vs positive distributions."""
    lines.append("\n=== 2. WEIGHTS (MISSING, NEGATIVE, |NEGATIVE| VS POSITIVE) ===")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for idx, (name, df) in enumerate([("train_test", train), ("validation", val)]):
        w = df["weight"].dropna()
        pos = w[w > 0]
        zero = w[w == 0]
        neg = w[w < 0]
        abs_neg = neg.abs()

        ks_stat, ks_p = stats.ks_2samp(pos, abs_neg)
        lines.append(
            f"\n[{name}] missing={int(df['weight'].isna().sum())}, "
            f"neg={len(neg)} ({len(neg)/len(df)*100:.2f}%), "
            f"zero={len(zero)}, pos={len(pos)}"
        )
        lines.append(
            f"  pos:     mean={pos.mean():.1f}, std={pos.std():.1f}, "
            f"q25={pos.quantile(0.25):.1f}, median={pos.median():.1f}, "
            f"q75={pos.quantile(0.75):.1f}, min={pos.min():.1f}, max={pos.max():.1f}"
        )
        lines.append(
            f"  |neg|:   mean={abs_neg.mean():.1f}, std={abs_neg.std():.1f}, "
            f"q25={abs_neg.quantile(0.25):.1f}, median={abs_neg.median():.1f}, "
            f"q75={abs_neg.quantile(0.75):.1f}, min={abs_neg.min():.1f}, max={abs_neg.max():.1f}"
        )
        lines.append(f"  KS test (pos vs |neg|): stat={ks_stat:.4f}, p={ks_p:.4f}")

        ax = axes[idx]
        bins = np.linspace(0, max(pos.max(), abs_neg.max()), 35)
        ax.hist(pos, bins=bins, density=True, alpha=0.55, label=f"Positive (n={len(pos):,})")
        ax.hist(abs_neg, bins=bins, density=True, alpha=0.55, label=f"|Negative| (n={len(abs_neg):,})")
        ax.set_title(f"{name}: Positive vs |Negative| Weight (KS p={ks_p:.3f})")
        ax.set_xlabel("Weight (lb)")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    fig.savefig(reports_dir / "eda_negative_weights.png")
    plt.close(fig)


def analyze_rpm_outliers(
    train: pd.DataFrame, reports_dir: Path, lines: list[str]
) -> None:
    """Analyze rate per mile by equipment and flag >2x or <0.5x equipment median."""
    lines.append("\n=== 3. RATE PER MILE & OUTLIERS ===")
    df = train.copy()
    df["rpm"] = df[TARGET_COL] / df["distance"]
    eq_medians = df.groupby("equipment")["rpm"].median()
    df["eq_median_rpm"] = df["equipment"].map(eq_medians)
    df["rpm_ratio"] = df["rpm"] / df["eq_median_rpm"]

    low_mask = df["rpm_ratio"] < 0.5
    high_mask = df["rpm_ratio"] > 2.0
    any_outlier = low_mask | high_mask

    lines.append(f"Overall rpm: min={df['rpm'].min():.3f}, median={df['rpm'].median():.3f}, max={df['rpm'].max():.3f}")
    lines.append(
        f"Outliers (<0.5x or >2.0x eq median): {int(any_outlier.sum())} / {len(df)} "
        f"({any_outlier.mean()*100:.2f}%), low={int(low_mask.sum())}, high={int(high_mask.sum())}"
    )
    for eq, grp in df.groupby("equipment"):
        out_cnt = int(((grp["rpm_ratio"] < 0.5) | (grp["rpm_ratio"] > 2.0)).sum())
        lines.append(
            f"  {eq}: n={len(grp):,}, median_rpm={grp['rpm'].median():.3f}, "
            f"mean_rpm={grp['rpm'].mean():.3f}, outliers={out_cnt} ({out_cnt/len(grp)*100:.2f}%)"
        )

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    equipments = sorted(df["equipment"].unique())
    data_to_plot = [df.loc[df["equipment"] == eq, "rpm_ratio"].clip(upper=4.0).values for eq in equipments]
    ax.boxplot(data_to_plot, tick_labels=equipments, showfliers=True)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="0.5x equipment median")
    ax.axhline(2.0, color="red", linestyle="--", linewidth=1.2, label="2.0x equipment median")
    ax.set_title("Rate per Mile / Equipment Median (clipped at 4.0x for display)")
    ax.set_ylabel("RPM / Equipment Median RPM")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "eda_rpm_outliers.png")
    plt.close(fig)


def analyze_distance(
    train: pd.DataFrame, val: pd.DataFrame, reports_dir: Path, lines: list[str]
) -> None:
    """Compare reported distance against straight-line haversine distance."""
    lines.append("\n=== 4. DISTANCE VS STRAIGHT-LINE HAVERSINE DISTANCE ===")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)

    for idx, (name, df) in enumerate([("train_test", train), ("validation", val)]):
        straight = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        ratio = df["distance"] / straight.replace(0, np.nan)
        corr = df["distance"].corr(straight)
        less_than_straight = int((df["distance"] < straight).sum())
        lines.append(
            f"[{name}] corr={corr:.4f}, ratio(dist/straight): "
            f"min={ratio.min():.3f}, q05={ratio.quantile(0.05):.3f}, "
            f"median={ratio.median():.3f}, q95={ratio.quantile(0.95):.3f}, max={ratio.max():.3f}, "
            f"dist<straight={less_than_straight}"
        )

        ax = axes[idx]
        sample = df.assign(straight=straight).sample(n=min(3000, len(df)), random_state=42)
        ax.scatter(sample["straight"], sample["distance"], s=6, alpha=0.35)
        lim = max(sample["straight"].max(), sample["distance"].max())
        ax.plot([0, lim], [0, lim], color="red", linestyle="--", linewidth=1.0, label="y = x")
        ax.set_title(f"{name}: Distance vs Haversine (r={corr:.3f})")
        ax.set_xlabel("Straight-line distance (miles)")
        ax.set_ylabel("Reported distance (miles)")
        ax.legend()

    fig.tight_layout()
    fig.savefig(reports_dir / "eda_distance_vs_haversine.png")
    plt.close(fig)


def analyze_monthly_trends(
    train: pd.DataFrame, val: pd.DataFrame, reports_dir: Path, lines: list[str]
) -> None:
    """Summarize monthly volume, posted_rate, and rate per mile."""
    lines.append("\n=== 5. MONTHLY TRENDS ===")
    tr = train.copy()
    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    tr["rpm"] = tr[TARGET_COL] / tr["distance"]

    tr_monthly = tr.groupby("month").agg(
        count=("load_id", "count"),
        mean_rate=(TARGET_COL, "mean"),
        median_rate=(TARGET_COL, "median"),
        mean_rpm=("rpm", "mean"),
        median_rpm=("rpm", "median"),
    )
    lines.append("Train monthly summary:")
    for month, row in tr_monthly.iterrows():
        lines.append(
            f"  {month}: n={int(row['count']):,}, mean_rate=${row['mean_rate']:.2f}, "
            f"median_rate=${row['median_rate']:.2f}, mean_rpm=${row['mean_rpm']:.3f}, "
            f"median_rpm=${row['median_rpm']:.3f}"
        )

    va = val.copy()
    va["month"] = va["date"].dt.to_period("M").astype(str)
    va_counts = va.groupby("month")["load_id"].count()
    lines.append("Validation monthly counts:")
    for month, cnt in va_counts.items():
        lines.append(f"  {month}: n={int(cnt):,}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    axes[0].bar(tr_monthly.index, tr_monthly["count"], label="Train")
    axes[0].bar(va_counts.index, va_counts.values, label="Validation")
    axes[0].set_title("Monthly Load Volume")
    axes[0].set_ylabel("Loads")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()

    axes[1].plot(tr_monthly.index, tr_monthly["median_rpm"], marker="o", label="Median RPM")
    axes[1].plot(tr_monthly.index, tr_monthly["mean_rpm"], marker="s", label="Mean RPM")
    axes[1].set_title("Train Monthly Rate per Mile ($/mi)")
    axes[1].set_ylabel("Rate per mile ($)")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(reports_dir / "eda_monthly_trends.png")
    plt.close(fig)


def analyze_unseen_cities_lanes(
    train: pd.DataFrame, val: pd.DataFrame, dec: pd.DataFrame, lines: list[str]
) -> None:
    """Check unseen cities and lanes in validation and December inputs."""
    lines.append("\n=== 6. UNSEEN CITIES AND LANES ===")
    tr_pickups = set(train["pickup"])
    tr_deliveries = set(train["delivery"])
    tr_cities = tr_pickups | tr_deliveries
    tr_lanes = set(zip(train["pickup"], train["delivery"]))

    va_pickups = set(val["pickup"])
    va_deliveries = set(val["delivery"])
    va_cities = va_pickups | va_deliveries
    va_lanes = set(zip(val["pickup"], val["delivery"]))

    unseen_cities = sorted(va_cities - tr_cities)
    unseen_pickups = sorted(va_pickups - tr_pickups)
    unseen_deliveries = sorted(va_deliveries - tr_deliveries)
    unseen_lanes = va_lanes - tr_lanes

    val_lane_series = list(zip(val["pickup"], val["delivery"]))
    unseen_lane_rows = sum(lane in unseen_lanes for lane in val_lane_series)
    unseen_city_rows = int(
        (~val["pickup"].isin(tr_cities) | ~val["delivery"].isin(tr_cities)).sum()
    )

    lines.append(f"Train unique cities: {len(tr_cities)}, unique lanes: {len(tr_lanes)}")
    lines.append(f"Validation unique cities: {len(va_cities)}, unique lanes: {len(va_lanes)}")
    lines.append(f"Unseen cities in validation: {len(unseen_cities)} -> {unseen_cities}")
    lines.append(f"Unseen pickup cities: {len(unseen_pickups)}, unseen delivery cities: {len(unseen_deliveries)}")
    lines.append(f"Validation rows with an unseen city: {unseen_city_rows} ({unseen_city_rows/len(val)*100:.2f}%)")
    lines.append(f"Unseen unique lanes in validation: {len(unseen_lanes)} / {len(va_lanes)} ({len(unseen_lanes)/len(va_lanes)*100:.2f}%)")
    lines.append(f"Validation rows on unseen lanes: {unseen_lane_rows} / {len(val)} ({unseen_lane_rows/len(val)*100:.2f}%)")

    dec_lane = (dec["pickup"].iloc[0], dec["delivery"].iloc[0])
    dec_lane_cnt = int(((train["pickup"] == dec_lane[0]) & (train["delivery"] == dec_lane[1])).sum())
    lines.append(f"December lane {dec_lane[0]} -> {dec_lane[1]} train count: {dec_lane_cnt}")


def analyze_signals_and_market_index(
    train: pd.DataFrame, val: pd.DataFrame, reports_dir: Path, lines: list[str]
) -> None:
    """Check monthly correlations of quote_signal & market_index with RPM, and daily market_index spread."""
    lines.append("\n=== 7. MONTHLY CORRELATIONS & WITHIN-DAY MARKET_INDEX ===")
    tr = train.copy()
    tr["month"] = tr["date"].dt.to_period("M").astype(str)
    tr["rpm"] = tr[TARGET_COL] / tr["distance"]

    months = sorted(tr["month"].unique())
    qs_pearson, mi_pearson = [], []
    lines.append("Monthly correlations with rate per mile (Pearson / Spearman):")
    for m in months:
        sub = tr[tr["month"] == m]
        qp = sub["quote_signal"].corr(sub["rpm"], method="pearson")
        qs = sub["quote_signal"].corr(sub["rpm"], method="spearman")
        mp = sub["market_index"].corr(sub["rpm"], method="pearson")
        ms = sub["market_index"].corr(sub["rpm"], method="spearman")
        qs_pearson.append(qp)
        mi_pearson.append(mp)
        lines.append(f"  {m}: quote_signal r={qp:+.3f} (rho={qs:+.3f}) | market_index r={mp:+.3f} (rho={ms:+.3f})")

    for name, df in [("train_test", train), ("validation", val)]:
        daily = df.groupby("date")["market_index"].agg(["count", "mean", "std", "min", "max"])
        daily["range"] = daily["max"] - daily["min"]
        overall_std = df["market_index"].std()
        lines.append(
            f"\n[{name}] market_index overall std={overall_std:.5f}; "
            f"within-day std: median={daily['std'].median():.5f}, max={daily['std'].max():.5f}; "
            f"within-day range (max-min): median={daily['range'].median():.5f}, max={daily['range'].max():.5f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    axes[0].plot(months, qs_pearson, marker="o", label="quote_signal vs RPM")
    axes[0].plot(months, mi_pearson, marker="s", label="market_index vs RPM")
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_title("Monthly Pearson Correlation with Rate per Mile")
    axes[0].set_ylabel("Pearson r")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()

    tr_daily_std = train.groupby("date")["market_index"].std().dropna()
    va_daily_std = val.groupby("date")["market_index"].std().dropna()
    axes[1].hist(tr_daily_std, bins=25, alpha=0.6, label=f"Train (med={tr_daily_std.median():.4f})")
    axes[1].hist(va_daily_std, bins=25, alpha=0.6, label=f"Val (med={va_daily_std.median():.4f})")
    axes[1].set_title("Within-Day Std Dev of market_index")
    axes[1].set_xlabel("Daily std(market_index)")
    axes[1].set_ylabel("Days")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(reports_dir / "eda_signals_and_market_index.png")
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train, val, template, dec = load_all_data()
    datasets = {
        "train_test": train,
        "validation": val,
        "validation_predictions_template": template,
        "december_chart_inputs": dec,
    }
    lines: list[str] = []
    summarize_basic(datasets, lines)
    analyze_weights(train, val, REPORTS_DIR, lines)
    analyze_rpm_outliers(train, REPORTS_DIR, lines)
    analyze_distance(train, val, REPORTS_DIR, lines)
    analyze_monthly_trends(train, val, REPORTS_DIR, lines)
    analyze_unseen_cities_lanes(train, val, dec, lines)
    analyze_signals_and_market_index(train, val, REPORTS_DIR, lines)

    summary_text = "\n".join(lines)
    (REPORTS_DIR / "eda_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
