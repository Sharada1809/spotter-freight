"""Phase 4 model comparison, ablation experiments, and LightGBM tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder

from src.config import RANDOM_SEED, TARGET_COL
from src.data import load_train_test
from src.features import (
    CATEGORICAL_COLS,
    fit_feature_state,
    get_numeric_cols,
    transform_features,
)
from src.validate import (
    FOLDS,
    TimeFold,
    compute_metrics,
    evaluate_predictions,
    predict_ridge_features,
    split_fold,
)

RIDGE_REF_FOLD_A_MAE = 109.99
RIDGE_REF_FOLD_B_MAE = 106.64
RIDGE_REF_COMBINED_MAE = 108.31


def _build_tree_preprocessor(use_market_index: bool) -> ColumnTransformer:
    num_cols = get_numeric_cols(use_market_index=use_market_index)
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )


def _filter_training_extremes(train_df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows outside [0.5x, 2.0x] training-fold equipment median RPM."""
    rpm = train_df[TARGET_COL] / train_df["distance"]
    eq_med = rpm.groupby(train_df["equipment"]).median()
    med_mapped = train_df["equipment"].map(eq_med)
    keep = (rpm >= 0.5 * med_mapped) & (rpm <= 2.0 * med_mapped)
    return train_df.loc[keep].copy()


def _prepare_xy(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_market_index: bool,
    include_quote_signal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = fit_feature_state(train_df)
    X_tr_df = transform_features(train_df, state, use_market_index=use_market_index)
    X_te_df = transform_features(test_df, state, use_market_index=use_market_index)

    prep = _build_tree_preprocessor(use_market_index=use_market_index)
    X_tr = prep.fit_transform(X_tr_df)
    X_te = prep.transform(X_te_df)

    if include_quote_signal:
        qs_med = float(train_df["quote_signal"].median())
        qs_tr = train_df["quote_signal"].fillna(qs_med).to_numpy(dtype=float).reshape(-1, 1)
        qs_te = test_df["quote_signal"].fillna(qs_med).to_numpy(dtype=float).reshape(-1, 1)
        X_tr = np.hstack([X_tr, qs_tr])
        X_te = np.hstack([X_te, qs_te])

    y_tr = np.log(
        train_df[TARGET_COL].to_numpy(dtype=float) / train_df["distance"].to_numpy(dtype=float)
    )
    return X_tr, y_tr, X_te


def predict_rf(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_market_index: bool = False,
) -> np.ndarray:
    """Fit RandomForestRegressor on log(rpm) and return dollar predictions."""
    X_tr, y_tr, X_te = _prepare_xy(train_df, test_df, use_market_index=use_market_index)
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf.fit(X_tr, y_tr)
    pred_log_rpm = rf.predict(X_te)
    return np.exp(pred_log_rpm) * test_df["distance"].to_numpy(dtype=float)


def predict_lgbm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_market_index: bool = False,
    objective: str = "regression",
    drop_train_extremes: bool = False,
    include_quote_signal: bool = False,
    lgb_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, int]:
    """Fit LGBMRegressor with early stopping on last training month, then refit on full train fold."""
    tr_used = _filter_training_extremes(train_df) if drop_train_extremes else train_df

    # Early stopping strictly on the last month of the training fold (never test months)
    last_month = tr_used["date"].dt.to_period("M").max()
    es_mask = tr_used["date"].dt.to_period("M") == last_month
    es_train = tr_used.loc[~es_mask].copy()
    es_val = tr_used.loc[es_mask].copy()

    X_es_tr, y_es_tr, X_es_val = _prepare_xy(
        es_train, es_val, use_market_index=use_market_index, include_quote_signal=include_quote_signal
    )
    y_es_val = np.log(
        es_val[TARGET_COL].to_numpy(dtype=float) / es_val["distance"].to_numpy(dtype=float)
    )

    params: dict[str, Any] = {
        "objective": objective,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if lgb_params:
        params.update(lgb_params)
        if params.get("subsample", 1.0) < 1.0:
            params["subsample_freq"] = 1

    es_model = lgb.LGBMRegressor(n_estimators=2000, **params)
    es_model.fit(
        X_es_tr,
        y_es_tr,
        eval_set=[(X_es_val, y_es_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iter = max(20, int(es_model.best_iteration_ or 200))

    # Refit on the full training fold with best_iter
    X_tr, y_tr, X_te = _prepare_xy(
        tr_used, test_df, use_market_index=use_market_index, include_quote_signal=include_quote_signal
    )
    final_model = lgb.LGBMRegressor(n_estimators=best_iter, **params)
    final_model.fit(X_tr, y_tr)
    pred_log_rpm = final_model.predict(X_te)
    return np.exp(pred_log_rpm) * test_df["distance"].to_numpy(dtype=float), best_iter


FINAL_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 10,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 10.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbosity": -1,
}


def train_final_model(train_df: pd.DataFrame) -> tuple[lgb.LGBMRegressor, Any, ColumnTransformer, int]:
    """Train final lgbm_tune_05 model on all Jan-Oct data using Oct for early stopping."""
    tr_used = _filter_training_extremes(train_df)

    last_month = tr_used["date"].dt.to_period("M").max()
    es_mask = tr_used["date"].dt.to_period("M") == last_month
    es_train = tr_used.loc[~es_mask].copy()
    es_val = tr_used.loc[es_mask].copy()

    X_es_tr, y_es_tr, X_es_val = _prepare_xy(
        es_train, es_val, use_market_index=False, include_quote_signal=False
    )
    y_es_val = np.log(
        es_val[TARGET_COL].to_numpy(dtype=float) / es_val["distance"].to_numpy(dtype=float)
    )

    es_model = lgb.LGBMRegressor(n_estimators=2000, **FINAL_LGBM_PARAMS)
    es_model.fit(
        X_es_tr,
        y_es_tr,
        eval_set=[(X_es_val, y_es_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iter = max(20, int(es_model.best_iteration_ or 200))

    # Fit final state, preprocessor, and model on all Jan-Oct filtered rows
    state = fit_feature_state(tr_used)
    X_tr_df = transform_features(tr_used, state, use_market_index=False)
    prep = _build_tree_preprocessor(use_market_index=False)
    X_tr = prep.fit_transform(X_tr_df)
    y_tr = np.log(
        tr_used[TARGET_COL].to_numpy(dtype=float) / tr_used["distance"].to_numpy(dtype=float)
    )

    final_model = lgb.LGBMRegressor(n_estimators=best_iter, **FINAL_LGBM_PARAMS)
    final_model.fit(X_tr, y_tr)
    return final_model, state, prep, best_iter


@dataclass
class ExperimentRow:
    name: str
    fold_a: dict[str, dict[str, float]]
    fold_b: dict[str, dict[str, float]]
    note: str = ""

    @property
    def combined_overall(self) -> dict[str, float]:
        return {
            k: float(np.mean([self.fold_a["overall"][k], self.fold_b["overall"][k]]))
            for k in ("mae", "mape", "rmse", "r2")
        }

    @property
    def combined_no_ext(self) -> dict[str, float]:
        return {
            k: float(np.mean([self.fold_a["no_extremes"][k], self.fold_b["no_extremes"][k]]))
            for k in ("mae", "mape", "rmse", "r2")
        }


def run_experiment(
    df: pd.DataFrame,
    name: str,
    model_fn,
) -> ExperimentRow:
    """Evaluate a model function on Fold A and Fold B."""
    fold_metrics = []
    notes = []
    for fold in FOLDS:
        train_df, test_df = split_fold(df, fold)
        out = model_fn(train_df, test_df)
        if isinstance(out, tuple):
            preds, info = out
            notes.append(f"{fold.name}:iters={info}")
        else:
            preds = out
        fold_metrics.append(evaluate_predictions(train_df, test_df, preds))
    return ExperimentRow(name=name, fold_a=fold_metrics[0], fold_b=fold_metrics[1], note=", ".join(notes))


def print_experiment_row(row: ExperimentRow) -> None:
    fa = row.fold_a["overall"]
    fb = row.fold_b["overall"]
    c = row.combined_overall
    cne = row.combined_no_ext
    extra = f" ({row.note})" if row.note else ""
    print(f"\n[{row.name}]{extra}")
    print(f"  Fold A:   MAE=${fa['mae']:7.2f} | MAPE={fa['mape']:5.2f}% | RMSE=${fa['rmse']:7.2f} | R2={fa['r2']:.4f}")
    print(f"  Fold B:   MAE=${fb['mae']:7.2f} | MAPE={fb['mape']:5.2f}% | RMSE=${fb['rmse']:7.2f} | R2={fb['r2']:.4f}")
    print(f"  Combined: MAE=${c['mae']:7.2f} | MAPE={c['mape']:5.2f}% | RMSE=${c['rmse']:7.2f} | R2={c['r2']:.4f}")
    print(f"  No-Ext:   MAE=${cne['mae']:7.2f} | MAPE={cne['mape']:5.2f}% | RMSE=${cne['rmse']:7.2f} | R2={cne['r2']:.4f}")


def sample_lgbm_trials(n_trials: int = 20) -> list[dict[str, Any]]:
    """Generate up to 20 reproducible LightGBM hyperparameter configurations."""
    rng = np.random.default_rng(RANDOM_SEED)
    trials = []
    for _ in range(n_trials):
        sub = float(rng.choice([0.7, 0.85, 1.0]))
        trials.append({
            "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.08])),
            "num_leaves": int(rng.choice([15, 31, 63, 95])),
            "min_child_samples": int(rng.choice([10, 20, 40, 80])),
            "subsample": sub,
            "subsample_freq": 1 if sub < 1.0 else 0,
            "colsample_bytree": float(rng.choice([0.7, 0.85, 1.0])),
            "reg_alpha": float(rng.choice([0.0, 0.1, 1.0, 5.0])),
            "reg_lambda": float(rng.choice([0.0, 1.0, 5.0, 10.0])),
        })
    return trials


def run_unseen_city_test_for_model(
    df: pd.DataFrame, model_name: str, model_fn
) -> None:
    """Repeat the 8-city unseen-city stress test (seed=42) for the chosen model."""
    fold_a_train, _ = split_fold(df, FOLDS[0])
    all_cities = sorted(set(fold_a_train["pickup"]) | set(fold_a_train["delivery"]))
    rng = np.random.default_rng(RANDOM_SEED)
    held_out = sorted(rng.choice(all_cities, size=8, replace=False).tolist())

    print(f"\n=== Unseen-City Stress Test for Chosen Model: {model_name} ===")
    print(f"  Held-out cities: {held_out}")
    all_metrics, held_metrics = [], []
    for fold in FOLDS:
        train_df, test_df = split_fold(df, fold)
        touch_mask = (
            test_df["pickup"].isin(held_out) | test_df["delivery"].isin(held_out)
        ).to_numpy()
        test_sub = test_df.loc[touch_mask].copy()
        y_true = test_sub[TARGET_COL].to_numpy(dtype=float)

        out_all = model_fn(train_df, test_sub)
        preds_all = out_all[0] if isinstance(out_all, tuple) else out_all
        m_all = compute_metrics(y_true, preds_all)
        all_metrics.append(m_all)

        keep_mask = ~(train_df["pickup"].isin(held_out) | train_df["delivery"].isin(held_out))
        train_red = train_df.loc[keep_mask].copy()
        out_held = model_fn(train_red, test_sub)
        preds_held = out_held[0] if isinstance(out_held, tuple) else out_held
        m_held = compute_metrics(y_true, preds_held)
        held_metrics.append(m_held)

        print(f"  {fold.name} (test={len(test_sub):,}):")
        print(f"    trained_all_cities   | MAE=${m_all['mae']:7.2f} | MAPE={m_all['mape']:5.2f}% | RMSE=${m_all['rmse']:7.2f} | R2={m_all['r2']:.4f}")
        print(f"    trained_cities_held  | MAE=${m_held['mae']:7.2f} | MAPE={m_held['mape']:5.2f}% | RMSE=${m_held['rmse']:7.2f} | R2={m_held['r2']:.4f}")

    for label, mlist in [("trained_all_cities", all_metrics), ("trained_cities_held", held_metrics)]:
        print(
            f"  Combined {label:<20} | MAE=${np.mean([m['mae'] for m in mlist]):7.2f} | "
            f"MAPE={np.mean([m['mape'] for m in mlist]):5.2f}% | "
            f"RMSE=${np.mean([m['rmse'] for m in mlist]):7.2f} | "
            f"R2={np.mean([m['r2'] for m in mlist]):.4f}"
        )


def main() -> None:
    df = load_train_test()

    print("=== STEP 4.1: Model Family & market_index Comparison ===")
    ridge_row = run_experiment(df, "ridge_no_mi", lambda tr, te: predict_ridge_features(tr, te, use_market_index=False))
    print_experiment_row(ridge_row)

    rf_with = run_experiment(df, "rf_with_mi", lambda tr, te: predict_rf(tr, te, use_market_index=True))
    print_experiment_row(rf_with)

    rf_no = run_experiment(df, "rf_no_mi", lambda tr, te: predict_rf(tr, te, use_market_index=False))
    print_experiment_row(rf_no)

    lgb_with = run_experiment(df, "lgbm_l2_with_mi", lambda tr, te: predict_lgbm(tr, te, use_market_index=True, objective="regression"))
    print_experiment_row(lgb_with)

    lgb_no = run_experiment(df, "lgbm_l2_no_mi", lambda tr, te: predict_lgbm(tr, te, use_market_index=False, objective="regression"))
    print_experiment_row(lgb_no)

    best_mi = lgb_with.combined_overall["mae"] < lgb_no.combined_overall["mae"]
    print(f"\n-> Better LightGBM market_index setting: use_market_index={best_mi}")

    print("\n=== STEP 4.2: LightGBM Loss Comparison (L2 vs L1 vs Huber) ===")
    lgb_l1 = run_experiment(df, f"lgbm_l1_mi={best_mi}", lambda tr, te: predict_lgbm(tr, te, use_market_index=best_mi, objective="regression_l1"))
    print_experiment_row(lgb_l1)

    lgb_huber = run_experiment(df, f"lgbm_huber_mi={best_mi}", lambda tr, te: predict_lgbm(tr, te, use_market_index=best_mi, objective="huber"))
    print_experiment_row(lgb_huber)

    loss_candidates = {
        "regression": lgb_with if best_mi else lgb_no,
        "regression_l1": lgb_l1,
        "huber": lgb_huber,
    }
    best_obj = min(loss_candidates, key=lambda k: loss_candidates[k].combined_overall["mae"])
    print(f"\n-> Best LightGBM objective: {best_obj}")

    print("\n=== STEP 4.3: Training-Fold Outlier Handling (Keep vs Drop Extremes) ===")
    lgb_drop = run_experiment(
        df,
        f"lgbm_{best_obj}_mi={best_mi}_drop_train_ext",
        lambda tr, te: predict_lgbm(tr, te, use_market_index=best_mi, objective=best_obj, drop_train_extremes=True),
    )
    print_experiment_row(lgb_drop)
    drop_ext = lgb_drop.combined_overall["mae"] < loss_candidates[best_obj].combined_overall["mae"]
    print(f"\n-> Drop training extremes? {drop_ext}")

    print("\n=== STEP 4.4: LightGBM Tuning (20 Trials, seed=42) ===")
    trials = sample_lgbm_trials(20)
    best_trial_row: ExperimentRow | None = None
    best_trial_params: dict[str, Any] = {}
    for idx, tparams in enumerate(trials, start=1):
        row = run_experiment(
            df,
            f"lgbm_tune_{idx:02d}",
            lambda tr, te, p=tparams: predict_lgbm(
                tr,
                te,
                use_market_index=best_mi,
                objective=best_obj,
                drop_train_extremes=drop_ext,
                lgb_params=p,
            ),
        )
        c = row.combined_overall
        fa = row.fold_a["overall"]["mae"]
        fb = row.fold_b["overall"]["mae"]
        print(f"  Trial {idx:02d}: FoldA=${fa:6.2f}, FoldB=${fb:6.2f}, Combined=${c['mae']:6.2f}, R2={c['r2']:.4f} | {tparams}")
        if best_trial_row is None or c["mae"] < best_trial_row.combined_overall["mae"]:
            best_trial_row = row
            best_trial_params = tparams

    assert best_trial_row is not None
    print("\nBest tuned LightGBM:")
    print_experiment_row(best_trial_row)
    print(f"  Params: {best_trial_params}")

    print("\n=== STEP 4.5: quote_signal Check on Final LightGBM Candidate ===")
    lgb_qs = run_experiment(
        df,
        "lgbm_tuned_plus_quote_signal",
        lambda tr, te: predict_lgbm(
            tr,
            te,
            use_market_index=best_mi,
            objective=best_obj,
            drop_train_extremes=drop_ext,
            include_quote_signal=True,
            lgb_params=best_trial_params,
        ),
    )
    print_experiment_row(lgb_qs)

    print("\n=== STEP 4.6: Final Model Selection ===")
    lgb_fa = best_trial_row.fold_a["overall"]["mae"]
    lgb_fb = best_trial_row.fold_b["overall"]["mae"]
    lgb_comb = best_trial_row.combined_overall["mae"]
    beats_ridge = (
        (lgb_fa < RIDGE_REF_FOLD_A_MAE)
        and (lgb_fb < RIDGE_REF_FOLD_B_MAE)
        and (lgb_comb <= RIDGE_REF_COMBINED_MAE - 3.0)
    )
    print(
        f"  Ridge Ref: FoldA=${RIDGE_REF_FOLD_A_MAE:.2f}, FoldB=${RIDGE_REF_FOLD_B_MAE:.2f}, Combined=${RIDGE_REF_COMBINED_MAE:.2f}"
    )
    print(
        f"  Tuned LGBM: FoldA=${lgb_fa:.2f}, FoldB=${lgb_fb:.2f}, Combined=${lgb_comb:.2f}"
    )
    print(f"  Clearly beats Ridge (both folds lower & >=$3.00 lower combined)? {beats_ridge}")

    if beats_ridge:
        chosen_name = f"lgbm_tuned ({best_obj}, mi={best_mi}, drop_ext={drop_ext})"
        chosen_fn = lambda tr, te: predict_lgbm(
            tr,
            te,
            use_market_index=best_mi,
            objective=best_obj,
            drop_train_extremes=drop_ext,
            lgb_params=best_trial_params,
        )
    else:
        chosen_name = "ridge_features_no_mi"
        chosen_fn = lambda tr, te: predict_ridge_features(tr, te, use_market_index=False)

    run_unseen_city_test_for_model(df, chosen_name, chosen_fn)


if __name__ == "__main__":
    main()
