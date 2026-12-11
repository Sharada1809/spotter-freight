"""Project-wide paths, constants, and schema definitions."""

from pathlib import Path

RANDOM_SEED = 42

# Paths relative to the project root
DATA_DIR = Path("data")
REPORTS_DIR = Path("reports")
DOCS_DIR = Path("docs")
SCORER_RESULTS_DIR = Path("scorer_results")

TRAIN_TEST_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
VALIDATION_TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_INPUTS_PATH = DATA_DIR / "december_chart_inputs.csv"

TARGET_COL = "posted_rate"
OUTPUT_COL = "predicted_rate"

FEATURE_COLS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
]

TRAIN_COLS = FEATURE_COLS + [TARGET_COL]
VALIDATION_COLS = FEATURE_COLS
TEMPLATE_COLS = ["load_id", OUTPUT_COL]
DECEMBER_COLS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]
