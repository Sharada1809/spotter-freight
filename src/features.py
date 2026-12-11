"""Feature engineering and training-fold-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_SEED

EARTH_RADIUS_MILES = 3958.7613

BASE_NUMERIC_COLS = [
    "distance",
    "log_distance",
    "straight_line_distance",
    "bearing_sin",
    "bearing_cos",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "weight",
    "weight_was_negative",
]

CATEGORICAL_COLS = ["equipment", "dayofweek"]


@dataclass(frozen=True)
class FeatureState:
    """Statistics fit strictly on the training fold for feature cleaning."""

    weight_medians_by_eq: dict[str, float]
    global_weight_median: float
    global_market_index_median: float


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in miles between pickup and delivery coordinates."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def initial_bearing_radians(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute initial compass bearing in radians from pickup to delivery."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)
    x = np.sin(dlambda) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)
    return np.arctan2(x, y)


def fit_feature_state(train_df: pd.DataFrame) -> FeatureState:
    """Fit imputation statistics strictly on the training fold."""
    abs_weight = train_df["weight"].abs()
    eq_medians = abs_weight.groupby(train_df["equipment"]).median().to_dict()
    global_weight_med = float(abs_weight.median())
    global_mi_med = float(train_df["market_index"].median())
    return FeatureState(
        weight_medians_by_eq={str(k): float(v) for k, v in eq_medians.items()},
        global_weight_median=global_weight_med,
        global_market_index_median=global_mi_med,
    )


def transform_features(
    df: pd.DataFrame, state: FeatureState, use_market_index: bool = True
) -> pd.DataFrame:
    """Clean and build model features using training-fold state."""
    out = pd.DataFrame(index=df.index)

    dist = df["distance"].astype(float)
    out["distance"] = dist
    out["log_distance"] = np.log(dist)
    out["straight_line_distance"] = haversine_miles(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    ).astype(float)

    bearing = initial_bearing_radians(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )
    out["bearing_sin"] = np.sin(bearing).astype(float)
    out["bearing_cos"] = np.cos(bearing).astype(float)

    out["pickup_lat"] = df["pickup_lat"].astype(float)
    out["pickup_lon"] = df["pickup_lon"].astype(float)
    out["delivery_lat"] = df["delivery_lat"].astype(float)
    out["delivery_lon"] = df["delivery_lon"].astype(float)

    # Phase 1 showed |negative weight| matches positive weight distribution
    out["weight_was_negative"] = (df["weight"] < 0).astype(float)
    eq_fill = df["equipment"].map(state.weight_medians_by_eq).fillna(state.global_weight_median)
    out["weight"] = df["weight"].abs().fillna(eq_fill).astype(float)

    if use_market_index:
        # Fill missing market_index with the median of the same day's feature values
        daily_median = df.groupby("date")["market_index"].transform("median")
        out["market_index"] = (
            df["market_index"].fillna(daily_median).fillna(state.global_market_index_median).astype(float)
        )

    out["equipment"] = df["equipment"].astype(str)
    out["dayofweek"] = df["date"].dt.dayofweek.astype(str)
    return out


def get_numeric_cols(use_market_index: bool = True) -> list[str]:
    """Return numeric feature column names for the given configuration."""
    return BASE_NUMERIC_COLS + (["market_index"] if use_market_index else [])


def build_ridge_pipeline(use_market_index: bool = True, alpha: float = 1.0) -> Pipeline:
    """Create a scikit-learn Ridge pipeline for the engineered feature set."""
    num_cols = get_numeric_cols(use_market_index=use_market_index)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return Pipeline([
        ("prep", preprocessor),
        ("ridge", Ridge(alpha=alpha, random_state=RANDOM_SEED)),
    ])
