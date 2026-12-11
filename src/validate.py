"""Time-based cross-validation and baseline models for Spotter Freight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED, TARGET_COL
from src.data import load_train_test
from src.features import build_ridge_pipeline, fit_feature_state, transform_features


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_end: str
    test_start: str
    test_end: str


FOLDS = [
    TimeFold(name="Fold A", train_end="2025-06-30", test_start="2025-07-01", test_end="2025-08-31"),
    TimeFold(name="Fold B", train_end="2025-08-31", test_start="2025-09-01", test_end="2025-10-31"),
]


def split_fold(df: pd.DataFrame, fold: TimeFold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by date into train and test folds."""
    train_mask = df["date"] <= pd.Timestamp(fold.train_end)
    test_mask = (df["date"] >= pd.Timestamp(fold.test_start)) & (
        df["date"] <= pd.Timestamp(fold.test_end)
    )
    return df.loc[train_mask].copy(), df.loc[test_mask].copy()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MAPE (%), RMSE, and R2."""
    if len(y_true) == 0:
        return {"n": 0, "mae": float("nan"), "mape": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_predictions(
    train_df: pd.DataFrame, test_df: pd.DataFrame, y_pred: np.ndarray
) -> dict[str, dict[str, float]]:
    """Evaluate predictions overall, without extreme RPM rows, and on seen/unseen lanes."""
    y_true = test_df[TARGET_COL].to_numpy(dtype=float)

    # Compute equipment median RPM strictly on the training fold
    train_rpm = train_df[TARGET_COL] / train_df["distance"]
    eq_medians = train_rpm.groupby(train_df["equipment"]).median()
    global_median = float(train_rpm.median())
    test_eq_med = test_df["equipment"].map(eq_medians).fillna(global_median)
    test_rpm = test_df[TARGET_COL] / test_df["distance"]
    non_extreme_mask = ((test_rpm >= 0.5 * test_eq_med) & (test_rpm <= 2.0 * test_eq_med)).to_numpy()

    train_lanes = set(zip(train_df["pickup"], train_df["delivery"]))
    seen_mask = np.array(
        [lane in train_lanes for lane in zip(test_df["pickup"], test_df["delivery"])],
        dtype=bool,
    )

    return {
        "overall": compute_metrics(y_true, y_pred),
        "no_extremes": compute_metrics(y_true[non_extreme_mask], y_pred[non_extreme_mask]),
        "seen_lanes": compute_metrics(y_true[seen_mask], y_pred[seen_mask]),
        "unseen_lanes": compute_metrics(y_true[~seen_mask], y_pred[~seen_mask]),
    }


def predict_eq_median_rpm(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Baseline 1: equipment median rate per mile (fit on train) * distance."""
    train_rpm = train_df[TARGET_COL] / train_df["distance"]
    eq_medians = train_rpm.groupby(train_df["equipment"]).median()
    global_median = float(train_rpm.median())
    pred_rpm = test_df["equipment"].map(eq_medians).fillna(global_median).to_numpy(dtype=float)
    return pred_rpm * test_df["distance"].to_numpy(dtype=float)


def _prepare_ridge_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build baseline Ridge features without fitting any statistics."""
    out = pd.DataFrame(index=df.index)
    out["distance"] = df["distance"].astype(float)
    out["log_distance"] = np.log(df["distance"].astype(float))
    # Phase 1 showed |negative weight| matches positive weight distribution
    out["weight_abs"] = df["weight"].abs().astype(float)
    out["pickup_lat"] = df["pickup_lat"].astype(float)
    out["pickup_lon"] = df["pickup_lon"].astype(float)
    out["delivery_lat"] = df["delivery_lat"].astype(float)
    out["delivery_lon"] = df["delivery_lon"].astype(float)
    out["market_index"] = df["market_index"].astype(float)
    out["equipment"] = df["equipment"].astype(str)
    out["dayofweek"] = df["date"].dt.dayofweek.astype(str)
    return out


def predict_ridge(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Baseline 2: Ridge regression on log(posted_rate / distance), converted back to dollars."""
    num_cols = [
        "distance",
        "log_distance",
        "weight_abs",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
    ]
    cat_cols = ["equipment", "dayofweek"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                cat_cols,
            ),
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        ("ridge", Ridge(alpha=1.0, random_state=RANDOM_SEED)),
    ])

    X_train = _prepare_ridge_features(train_df)
    y_train_log_rpm = np.log(train_df[TARGET_COL].to_numpy(dtype=float) / train_df["distance"].to_numpy(dtype=float))
    model.fit(X_train, y_train_log_rpm)

    X_test = _prepare_ridge_features(test_df)
    pred_log_rpm = model.predict(X_test)
    return np.exp(pred_log_rpm) * test_df["distance"].to_numpy(dtype=float)


def predict_ridge_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame, use_market_index: bool = True
) -> np.ndarray:
    """Predict dollar rates using Phase 3 engineered features and Ridge on log(rpm)."""
    state = fit_feature_state(train_df)
    X_train = transform_features(train_df, state, use_market_index=use_market_index)
    X_test = transform_features(test_df, state, use_market_index=use_market_index)

    y_train_log_rpm = np.log(
        train_df[TARGET_COL].to_numpy(dtype=float) / train_df["distance"].to_numpy(dtype=float)
    )
    model = build_ridge_pipeline(use_market_index=use_market_index, alpha=1.0)
    model.fit(X_train, y_train_log_rpm)

    pred_log_rpm = model.predict(X_test)
    return np.exp(pred_log_rpm) * test_df["distance"].to_numpy(dtype=float)


def run_baselines(df: pd.DataFrame) -> dict[str, list[dict]]:
    """Run all baseline and Phase 3 feature models across expanding time folds."""
    models: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]] = {
        "eq_median_rpm": predict_eq_median_rpm,
        "ridge_log_rpm": predict_ridge,
        "ridge_features_with_mi": lambda tr, te: predict_ridge_features(tr, te, use_market_index=True),
        "ridge_features_no_mi": lambda tr, te: predict_ridge_features(tr, te, use_market_index=False),
    }
    results: dict[str, list[dict]] = {}

    for model_name, predict_fn in models.items():
        fold_results = []
        for fold in FOLDS:
            train_df, test_df = split_fold(df, fold)
            preds = predict_fn(train_df, test_df)
            metrics = evaluate_predictions(train_df, test_df, preds)
            fold_results.append({
                "fold": fold.name,
                "train_n": len(train_df),
                "test_n": len(test_df),
                "metrics": metrics,
            })
        results[model_name] = fold_results
    return results


def run_monthly_log_residual_check(df: pd.DataFrame) -> str:
    """Report median log residual log(y_true / y_pred) by test month with and without market_index."""
    lines = ["\n=== Monthly Median Log Residual: log(y_true / y_pred) ==="]
    for use_mi in (True, False):
        label = "ridge_features_with_mi" if use_mi else "ridge_features_no_mi"
        lines.append(f"  Model: {label}")
        for fold in FOLDS:
            train_df, test_df = split_fold(df, fold)
            preds = predict_ridge_features(train_df, test_df, use_market_index=use_mi)
            tmp = pd.DataFrame({
                "month": test_df["date"].dt.to_period("M").astype(str).values,
                "log_resid": np.log(test_df[TARGET_COL].to_numpy(dtype=float) / preds),
            })
            for month, grp in tmp.groupby("month"):
                med = float(grp["log_resid"].median())
                lines.append(
                    f"    {fold.name} | {month} (n={len(grp):,}): median_log_resid={med:+.5f} ({(np.exp(med)-1)*100:+.2f}%)"
                )
    return "\n".join(lines)


def run_unseen_city_stress_test(df: pd.DataFrame) -> str:
    """Hold out the same 8 cities across both folds and measure unseen-city cost."""
    fold_a_train, _ = split_fold(df, FOLDS[0])
    all_cities = sorted(set(fold_a_train["pickup"]) | set(fold_a_train["delivery"]))
    rng = np.random.default_rng(RANDOM_SEED)
    held_out = sorted(rng.choice(all_cities, size=8, replace=False).tolist())

    lines = [
        "\n=== Unseen-City Stress Test (8 held-out cities, seed=42) ===",
        f"  Held-out cities: {held_out}",
    ]

    all_city_metrics = []
    held_out_metrics = []
    for fold in FOLDS:
        train_df, test_df = split_fold(df, fold)
        test_touch_mask = (
            test_df["pickup"].isin(held_out) | test_df["delivery"].isin(held_out)
        ).to_numpy()
        test_sub = test_df.loc[test_touch_mask].copy()
        y_true = test_sub[TARGET_COL].to_numpy(dtype=float)

        # 1) Trained with all cities
        preds_all = predict_ridge_features(train_df, test_sub, use_market_index=True)
        m_all = compute_metrics(y_true, preds_all)
        all_city_metrics.append(m_all)

        # 2) Trained with the 8 cities removed from training
        train_keep_mask = ~(train_df["pickup"].isin(held_out) | train_df["delivery"].isin(held_out))
        train_reduced = train_df.loc[train_keep_mask].copy()
        preds_unseen = predict_ridge_features(train_reduced, test_sub, use_market_index=True)
        m_unseen = compute_metrics(y_true, preds_unseen)
        held_out_metrics.append(m_unseen)

        lines.append(f"  {fold.name} (test rows touching 8 cities = {len(test_sub):,}, train kept = {len(train_reduced):,}/{len(train_df):,}):")
        lines.append(
            f"    trained_all_cities   | MAE=${m_all['mae']:>7.2f} | MAPE={m_all['mape']:>6.2f}% | "
            f"RMSE=${m_all['rmse']:>7.2f} | R2={m_all['r2']:>6.4f}"
        )
        lines.append(
            f"    trained_cities_held  | MAE=${m_unseen['mae']:>7.2f} | MAPE={m_unseen['mape']:>6.2f}% | "
            f"RMSE=${m_unseen['rmse']:>7.2f} | R2={m_unseen['r2']:>6.4f}"
        )

    lines.append("  Combined (Mean of Fold A & Fold B):")
    for label, mlist in [("trained_all_cities", all_city_metrics), ("trained_cities_held", held_out_metrics)]:
        lines.append(
            f"    {label:<20} | MAE=${np.mean([m['mae'] for m in mlist]):>7.2f} | "
            f"MAPE={np.mean([m['mape'] for m in mlist]):>6.2f}% | "
            f"RMSE=${np.mean([m['rmse'] for m in mlist]):>7.2f} | "
            f"R2={np.mean([m['r2'] for m in mlist]):>6.4f}"
        )
    return "\n".join(lines)


def format_results(results: dict[str, list[dict]]) -> str:
    """Format per-fold and combined (average Fold A & B) metrics for display."""
    lines: list[str] = []
    subsets = ["overall", "no_extremes", "seen_lanes", "unseen_lanes"]
    for model_name, fold_list in results.items():
        lines.append(f"\n=== Model: {model_name} ===")
        for entry in fold_list:
            lines.append(
                f"  {entry['fold']} (train={entry['train_n']:,}, test={entry['test_n']:,}):"
            )
            for sub in subsets:
                m = entry["metrics"][sub]
                lines.append(
                    f"    {sub:<13} n={m['n']:>5,} | MAE=${m['mae']:>7.2f} | "
                    f"MAPE={m['mape']:>6.2f}% | RMSE=${m['rmse']:>7.2f} | R2={m['r2']:>6.4f}"
                )
        lines.append("  Combined (Mean of Fold A & Fold B):")
        for sub in subsets:
            avg_mae = np.mean([e["metrics"][sub]["mae"] for e in fold_list])
            avg_mape = np.mean([e["metrics"][sub]["mape"] for e in fold_list])
            avg_rmse = np.mean([e["metrics"][sub]["rmse"] for e in fold_list])
            avg_r2 = np.mean([e["metrics"][sub]["r2"] for e in fold_list])
            lines.append(
                f"    {sub:<13}          | MAE=${avg_mae:>7.2f} | "
                f"MAPE={avg_mape:>6.2f}% | RMSE=${avg_rmse:>7.2f} | R2={avg_r2:>6.4f}"
            )
    return "\n".join(lines)


def main() -> None:
    df = load_train_test()
    results = run_baselines(df)
    print(format_results(results))
    print(run_monthly_log_residual_check(df))
    print(run_unseen_city_stress_test(df))


if __name__ == "__main__":
    main()
