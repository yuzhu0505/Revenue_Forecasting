# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Setup & Run (Windows)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Train all three models end-to-end
$env:PYTHONIOENCODING="utf-8"; python main.py
```

### Setup & Run (Mac / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train all three models end-to-end (Mac 預設即為 UTF-8)
python3 main.py
```

# Retrain a single model and update comparison table
$env:PYTHONIOENCODING="utf-8"; python run_single.py XGBoost
$env:PYTHONIOENCODING="utf-8"; python run_single.py LightGBM
$env:PYTHONIOENCODING="utf-8"; python run_single.py CatBoost
$env:PYTHONIOENCODING="utf-8"; python run_single.py RandomForest

# IsActivity ablation (16 combinations, ~30 min)
$env:PYTHONIOENCODING="utf-8"; python run_ablation.py

# Re-run SHAP only (no retraining, loads saved .pkl)
$env:PYTHONIOENCODING="utf-8"; python run_shap_only.py XGBoost
$env:PYTHONIOENCODING="utf-8"; python run_shap_only.py all
```

`$env:PYTHONIOENCODING="utf-8"` is required on Windows to avoid cp950 encoding errors with Chinese output.

## Architecture

The pipeline runs: data load → feature engineering → encode → Optuna tune → fit → evaluate → visualize → SHAP.

- **`src/config.py`** — single source of truth for all paths, date ranges, feature lists, and Optuna settings (`N_TRIALS=50`, `CV_N_SPLITS=5`)
- **`src/data_loader.py`** — reads Excel, reindexes to fill missing dates (Revenue/counts → 0, rates → ffill/bfill, WeekdayTag → recalculated from date index)
- **`src/feature_engineering.py`** — adds temporal/holiday/lag features; `_POSITIVE_ACTIVITIES` (module-level set) controls which activities map to `IsActivity=1`; three separate encode functions for each model family
- **`src/tuner.py`** — Optuna TPE with `TimeSeriesSplit` CV; each model has its own `_*_space()` search function
- **`src/evaluator.py`** — uses SMAPE (not MAPE) to avoid zero-division; `build_comparison_table` writes `outputs/results/comparison_table.csv`
- **`src/interpretability.py`** — SHAP TreeExplainer; produces beeswarm, importance bar, 5 dependence plots (controllable features × HolidayTag), AverageRate × Day_Type interaction, 3 waterfall plots, and `pricing_insights_<Model>.csv`
- **`src/models/`** — `BaseModel` (joblib save/load); subclasses pass categorical features differently: XGBoost uses `pd.Categorical` + `enable_categorical=True`, LightGBM uses `cat.codes` + `categorical_feature=`, CatBoost passes string columns directly

## Feature Set (18 features)

| Category | Features |
|----------|----------|
| Pricing (controllable) | `AverageRate`, `MinimumRate`, `MaximumRate`, `StopSellCount` |
| Date/Holiday | `Month`, `WeekdayTag`, `DayOfMonth`, `IsHoliday`, `ConsecutiveHolidayDays`, `DaysUntilNextHoliday`, `DaysSinceLastHoliday`, `VocationTag` |
| Activity | `IsActivity` — 1 if date belongs to one of 6 positive-effect activities, else 0 |
| Lag/Ratio | `Revenue_Lag364`, `Revenue_Lag182`, `Revenue_Lag_Holiday_Pos`, `Revenue_SameMonthWeekday_Avg`, `AverageRate_YoY_Ratio` |

`AvailableQuantity` excluded — Pearson r = −0.76 with `StopSellCount`, causes multicollinearity (SMAPE degrades to 33.11% when both included).

`Year` excluded — cold-start problem (only Jan 2026 in training anchored Year=2026 to low-revenue, suppressing Spring Festival predictions).

## Data Split

- Train: `2022-06-01` to `2026-01-31` (~1,341 days; pre-2022-06 excluded as pandemic period)
- Test: `2026-02-01` to `2026-04-30` (89 days, last 3 months of `DATA_END`)

## Known Limitation

Spring Festival 2026 (around 2026-02-17) is predicted as a trough instead of a peak. Root cause: 2026 Spring Festival `AverageRate` was less than half of historical years (hotel switched to a low-price/high-occupancy strategy), which is out-of-distribution. SHAP shows `MinimumRate=1900` and low `AverageRate` both contributing large negative values. `Revenue_Lag364` has been added to address this — the lag value from Spring Festival 2025 provides a strong positive anchor. Trade-off: `Revenue_Lag364` is non-controllable and will reduce the relative SHAP contribution of pricing features on peak days.
