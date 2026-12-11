# Spotter Freight Rate Prediction

Predicts freight load rates (`posted_rate`) for `data/validation.csv` (12,000 loads, Nov–Dec 2025) and `data/december_chart_inputs.csv` (31 fixed-lane daily loads, Dec 2025) using `data/train_test.csv` (48,000 loads, Jan–Oct 2025).

## Approach & Key Results

- **Validation**: Expanding time-based splits only — **Fold A** (train Jan–Jun, test Jul–Aug) and **Fold B** (train Jan–Aug, test Sep–Oct). Early stopping uses strictly the last month of each training fold (`Jun`, `Aug`, and `Oct` for the final model).
- **Key Data Decisions**:
  - Negative `weight` values are converted via `abs(weight)` with a `weight_was_negative` flag; missing weights are imputed with the training-fold median by `equipment`.
  - Excluded `quote_signal` (monthly correlation with rate per mile flips between `+0.97` and `-0.97`, and collapses to `~0.01` with distance in Nov–Dec) and excluded `market_index` (caused `+4.5%` to `+5.2%` Sep–Oct underprediction bias in Ridge and is absent from December inputs).
  - Geographic features (`pickup_lat/lon`, `delivery_lat/lon`, `distance`, `log_distance`, `straight_line_distance`, `bearing_sin`, `bearing_cos`) generalize to unseen cities (`+$2.91` MAE cost in an 8-city holdout stress test).
- **Chosen Model (`lgbm_tune_05`)**: LightGBM (`regression_l1` loss) predicting `log(posted_rate / distance)` (converted back via `exp(pred) * distance`), with extreme training outliers (`<0.5x` or `>2.0x` equipment median RPM) filtered from training folds only.
  - **Fold A**: MAE `$104.40`, MAPE `4.44%`, RMSE `$623.37`, R² `0.8251`
  - **Fold B**: MAE `$98.22`, MAPE `4.32%`, RMSE `$630.62`, R² `0.8292`
  - **Combined (Mean A & B)**: MAE `$101.31`, MAPE `4.38%`, RMSE `$627.00`, R² `0.8272` (non-extreme loads: MAE `$47.61`, R² `0.9967`), beating Ridge (`$108.31` MAE) on both folds.

## Setup

1. Place the four assessment CSV files inside `data/` at the repository root:
   - `data/train_test.csv`
   - `data/validation.csv`
   - `data/validation_predictions_template.csv`
   - `data/december_chart_inputs.csv`

2. Create and activate a virtual environment (Python 3.12+ recommended), then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

## Run Order (From a Clean Clone)

Run the modules in order from the repository root:

```bash
# 1. Exploratory data analysis (prints summary and saves figures to reports/)
python -m src.eda

# 2. Time-based validation baselines and feature/unseen-city checks
python -m src.validate

# 3. Model comparison, ablations, and LightGBM tuning (20 trials)
python -m src.train

# 4. Retrain final model on Jan-Oct and generate validation_predictions.csv + data/december_chart_inputs.csv
python -m src.predict

# 5. Validate output files and generate scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Repository Layout

- `src/`: `config.py`, `data.py`, `eda.py`, `features.py`, `validate.py`, `train.py`, `predict.py`
- `score.py`: Official submission validator and December chart generator
- `docs/`: `EDA_FINDINGS.md`, `DECISIONS.md`, `EXPERIMENTS.md`, `PROGRESS.md`
- `reports/`: EDA figures and `assessment_report.pdf`
- `scorer_results/`: Generated `candidate_december.png`
