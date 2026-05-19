"""
XGBoost Tweedie 損失函數實驗：
  1. variance_power CV 掃描（p = 1.1 ~ 1.9，固定其他超參數）
  2. 以最佳 p 為固定設定，Optuna 50 trials 調架構超參數
  3. 與 baseline 比較
用法：python run_tweedie_xgboost.py
"""
import sys
import io
import time
import warnings
import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from dateutil.relativedelta import relativedelta
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.config import DATA_END, N_TRIALS, CV_N_SPLITS, RANDOM_STATE
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.evaluator import evaluate

BASELINES = {
    "STL + XGBoost": {"R2": 0.4759, "MAE": 38_358, "RMSE": 54_299, "SMAPE": 32.52},
    "純 XGBoost":    {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77},
    "LightGBM":      {"R2": 0.430,  "MAE": 42_324, "RMSE": 56_634, "SMAPE": 37.31},
}

# 掃描 p 時固定的架構超參數（用於排除架構差異干擾）
SWEEP_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
}

POWER_GRID = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]


def cv_rmse(X_train, y_train, params, n_splits=CV_N_SPLITS):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_rmses = []
    for train_idx, val_idx in tscv.split(X_train):
        X_tr = X_train.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]
        m = XGBoostModel(params=params)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)
        fold_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))
    return float(np.mean(fold_rmses))


def main():
    # --- 資料載入與切分 ---
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_train  = train_df["Revenue"]
    y_test   = test_df["Revenue"]

    X_tr, enc = encode_for_xgboost(train_df.drop(columns=["Revenue"]), fit=True)
    X_te, _   = encode_for_xgboost(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)

    # ── Step 1：variance_power 掃描 ──────────────────────────────────────────
    print("Step 1：variance_power CV 掃描")
    print(f"  {'p':>4}  {'CV RMSE':>12}")
    print(f"  {'-'*20}")
    sweep_results = {}
    for p in POWER_GRID:
        params = {
            **SWEEP_PARAMS,
            "objective": "reg:tweedie",
            "tweedie_variance_power": p,
        }
        rmse = cv_rmse(X_tr, y_train, params)
        sweep_results[p] = rmse
        print(f"  {p:.1f}  {rmse:>12,.0f}")

    best_p = min(sweep_results, key=sweep_results.get)
    print(f"\n  → 最佳 p = {best_p}  (CV RMSE = {sweep_results[best_p]:,.0f})")

    # ── Step 2：Optuna 調架構超參數（best_p 固定）────────────────────────────
    print(f"\nStep 2：Optuna {N_TRIALS} trials（tweedie_variance_power={best_p} 固定）")

    def optuna_objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 1000),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "objective":         "reg:tweedie",
            "tweedie_variance_power": best_p,
        }
        return cv_rmse(X_tr, y_train, params)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    t0 = time.time()
    study.optimize(optuna_objective, n_trials=N_TRIALS, show_progress_bar=True)
    tune_time = time.time() - t0
    print(f"  最佳 CV RMSE：{study.best_value:,.0f}，耗時：{tune_time:.1f}s")
    print(f"  最佳參數：{study.best_params}")

    # ── Step 3：最終訓練與評估 ───────────────────────────────────────────────
    final_params = {
        **study.best_params,
        "objective": "reg:tweedie",
        "tweedie_variance_power": best_p,
    }
    model = XGBoostModel(params=final_params)
    model.fit(X_tr, y_train)

    train_m = evaluate(y_train, model.predict(X_tr))
    test_m  = evaluate(y_test,  model.predict(X_te))

    sep = "-" * 72
    print(f"\n{'='*72}")
    print(f"XGBoost Tweedie（p={best_p}）結果")
    print(sep)
    print(f"  [Train] R²={train_m['R2']:.4f}  MAE={train_m['MAE']:>10,.0f}"
          f"  RMSE={train_m['RMSE']:>10,.0f}  SMAPE={train_m['SMAPE']:.2f}%")
    print(f"  [Test ] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")

    print(f"\n── 比較（Test）──")
    print(f"  {'模型':<34}  {'R²':>7}  {'SMAPE':>8}")
    print(f"  {'-'*54}")
    print(f"  {f'XGBoost Tweedie (p={best_p})':<34}  {test_m['R2']:>7.4f}  {test_m['SMAPE']:>7.2f}%")
    for name, b in BASELINES.items():
        print(f"  {name:<34}  {b['R2']:>7.4f}  {b['SMAPE']:>7.2f}%")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
