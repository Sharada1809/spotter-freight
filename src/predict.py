"""Generate final validation and December chart predictions and run sanity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DECEMBER_INPUTS_PATH, OUTPUT_COL, TARGET_COL
from src.data import load_all_data
from src.features import transform_features
from src.train import train_final_model


def _build_city_coords(train_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Compute median lat/lon per city from training data for coordinate-free inputs."""
    pickups = train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    deliveries = train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickups, deliveries], ignore_index=True)
    medians = combined.groupby("city")[["lat", "lon"]].median()
    return medians["lat"].to_dict(), medians["lon"].to_dict()


def main() -> None:
    train, val, template, dec = load_all_data()

    model, state, prep, best_iter = train_final_model(train)
    print(f"Final model trained on Jan-Oct (early-stop Oct best_iter={best_iter}).")

    # 1. Predict validation.csv in exact template row order
    X_val_df = transform_features(val, state, use_market_index=False)
    X_val = prep.transform(X_val_df)
    val_preds = np.exp(model.predict(X_val)) * val["distance"].to_numpy(dtype=float)

    pred_map = dict(zip(val["load_id"], val_preds))
    out_val = template[["load_id"]].copy()
    out_val[OUTPUT_COL] = out_val["load_id"].map(pred_map).round(2)
    out_val.to_csv(Path("validation_predictions.csv"), index=False)

    # 2. Predict data/december_chart_inputs.csv using training city coordinates
    city_lat, city_lon = _build_city_coords(train)
    dec_feat_in = dec.copy()
    dec_feat_in["pickup_lat"] = dec_feat_in["pickup"].map(city_lat)
    dec_feat_in["pickup_lon"] = dec_feat_in["pickup"].map(city_lon)
    dec_feat_in["delivery_lat"] = dec_feat_in["delivery"].map(city_lat)
    dec_feat_in["delivery_lon"] = dec_feat_in["delivery"].map(city_lon)
    dec_feat_in["market_index"] = np.nan

    X_dec_df = transform_features(dec_feat_in, state, use_market_index=False)
    X_dec = prep.transform(X_dec_df)
    dec_preds = np.exp(model.predict(X_dec)) * dec["distance"].to_numpy(dtype=float)

    out_dec = dec.copy()
    out_dec["date"] = out_dec["date"].dt.strftime("%Y-%m-%d")
    out_dec[OUTPUT_COL] = np.round(dec_preds, 2)
    out_dec.to_csv(DECEMBER_INPUTS_PATH, index=False)

    # 3. Sanity checks
    print("\n=== Validation Predictions Check ===")
    print(f"Rows: {len(out_val):,}, missing: {int(out_val[OUTPUT_COL].isna().sum())}, <=0: {int((out_val[OUTPUT_COL] <= 0).sum())}")

    train_rpm = train[TARGET_COL] / train["distance"]
    val_rpm = val_preds / val["distance"].to_numpy(dtype=float)
    val_nov_mask = (val["date"].dt.month == 11).to_numpy()
    val_dec_mask = (val["date"].dt.month == 12).to_numpy()

    print(
        f"Train RPM (Jan-Oct):     median=${train_rpm.median():.3f}, mean=${train_rpm.mean():.3f}, "
        f"q25=${train_rpm.quantile(0.25):.3f}, q75=${train_rpm.quantile(0.75):.3f}"
    )
    print(
        f"Pred RPM (Nov-Dec all):  median=${np.median(val_rpm):.3f}, mean=${np.mean(val_rpm):.3f}, "
        f"q25=${np.quantile(val_rpm, 0.25):.3f}, q75=${np.quantile(val_rpm, 0.75):.3f}"
    )
    print(f"Pred RPM (Nov 2025):     median=${np.median(val_rpm[val_nov_mask]):.3f}, mean=${np.mean(val_rpm[val_nov_mask]):.3f}")
    print(f"Pred RPM (Dec 2025):     median=${np.median(val_rpm[val_dec_mask]):.3f}, mean=${np.mean(val_rpm[val_dec_mask]):.3f}")

    print("\n=== December Chart Predictions Check ===")
    print(f"Rows: {len(out_dec)}, missing: {int(out_dec[OUTPUT_COL].isna().sum())}, <=0: {int((out_dec[OUTPUT_COL] <= 0).sum())}")
    min_idx = int(out_dec[OUTPUT_COL].idxmin())
    max_idx = int(out_dec[OUTPUT_COL].idxmax())
    print(
        f"December min: ${out_dec.loc[min_idx, OUTPUT_COL]:.2f} on {out_dec.loc[min_idx, 'date']} | "
        f"max: ${out_dec.loc[max_idx, OUTPUT_COL]:.2f} on {out_dec.loc[max_idx, 'date']} | "
        f"mean: ${out_dec[OUTPUT_COL].mean():.2f}"
    )


if __name__ == "__main__":
    main()
