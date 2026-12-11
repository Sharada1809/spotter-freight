"""Load and validate the four assessment CSV datasets."""

from pathlib import Path
import pandas as pd

from src.config import (
    DECEMBER_COLS,
    DECEMBER_INPUTS_PATH,
    TEMPLATE_COLS,
    TRAIN_COLS,
    TRAIN_TEST_PATH,
    VALIDATION_COLS,
    VALIDATION_PATH,
    VALIDATION_TEMPLATE_PATH,
)


def _check_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    if list(df.columns) != expected:
        raise ValueError(
            f"{name}: expected columns {expected}, got {list(df.columns)}"
        )


def _check_unique_ids(df: pd.DataFrame, name: str) -> None:
    if df["load_id"].isna().any():
        raise ValueError(f"{name}: contains missing load_id values")
    dup_count = int(df["load_id"].duplicated().sum())
    if dup_count > 0:
        raise ValueError(f"{name}: contains {dup_count} duplicate load_id values")


def _parse_dates(df: pd.DataFrame, name: str) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    bad_dates = int(out["date"].isna().sum())
    if bad_dates > 0:
        raise ValueError(f"{name}: {bad_dates} rows have unparseable dates")
    return out


def load_train_test(path: Path = TRAIN_TEST_PATH) -> pd.DataFrame:
    """Load train_test.csv, parse dates, and verify schema and IDs."""
    df = pd.read_csv(path)
    _check_columns(df, TRAIN_COLS, "train_test.csv")
    _check_unique_ids(df, "train_test.csv")
    return _parse_dates(df, "train_test.csv")


def load_validation(path: Path = VALIDATION_PATH) -> pd.DataFrame:
    """Load validation.csv, parse dates, and verify schema and IDs."""
    df = pd.read_csv(path)
    _check_columns(df, VALIDATION_COLS, "validation.csv")
    _check_unique_ids(df, "validation.csv")
    return _parse_dates(df, "validation.csv")


def load_validation_template(path: Path = VALIDATION_TEMPLATE_PATH) -> pd.DataFrame:
    """Load validation_predictions_template.csv and verify schema and IDs."""
    df = pd.read_csv(path)
    _check_columns(df, TEMPLATE_COLS, "validation_predictions_template.csv")
    _check_unique_ids(df, "validation_predictions_template.csv")
    return df


def load_december_inputs(path: Path = DECEMBER_INPUTS_PATH) -> pd.DataFrame:
    """Load december_chart_inputs.csv, parse dates, and verify schema."""
    df = pd.read_csv(path)
    _check_columns(df, DECEMBER_COLS, "december_chart_inputs.csv")
    return _parse_dates(df, "december_chart_inputs.csv")


def load_all_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all four CSVs and verify validation IDs match the template."""
    train = load_train_test()
    val = load_validation()
    template = load_validation_template()
    dec = load_december_inputs()

    if set(val["load_id"]) != set(template["load_id"]):
        raise ValueError(
            "validation.csv load_ids do not match validation_predictions_template.csv"
        )
    return train, val, template, dec
