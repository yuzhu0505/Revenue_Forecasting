"""
STL 分解 + XGBoost 兩階段實驗腳本。
步驟：
  1. STL(period=7) 分解訓練集 Revenue → seasonal_train
  2. 去季節化目標：y_train_ds = y_train - seasonal_train
  3. XGBoost (Optuna 50 trials) 訓練在 y_train_ds 上
  4. 測試集預測：XGBoost 預測值 + 擴展的週季節係數（依星期幾平均）
用法：python run_stl_xgboost.py
"""
import sys
import io
import warnings
import pandas as pd
from dateutil.relativedelta import relativedelta
from statsmodels.tsa.seasonal import STL

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, N_TRIALS
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.tuner import tune_model
from src.evaluator import evaluate

BASELINE = {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77}
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def main():
    # --- 資料載入與切分 ---
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_train  = train_df["Revenue"]
    y_test   = test_df["Revenue"]

    # --- STL 分解 ---
    print("STL 分解訓練集（period=7）...")
    stl_result   = STL(y_train, period=7, robust=True).fit()
    seasonal_train = pd.Series(stl_result.seasonal, index=train_df.index)
    y_train_ds   = y_train - seasonal_train

    print(f"  原始 y_train std：{y_train.std():>10,.0f}")
    print(f"  去季節化後  std：{y_train_ds.std():>10,.0f}")

    # 週季節係數（依 dayofweek 平均，用於擴展到測試集）
    coeff = seasonal_train.groupby(seasonal_train.index.dayofweek).mean()
    print("  週季節係數（0=Mon…6=Sun）：")
    for dow, val in coeff.items():
        print(f"    {DOW_NAMES[dow]}: {val:+,.0f}")

    seasonal_test = pd.Series(
        [coeff[d.dayofweek] for d in test_df.index],
        index=test_df.index,
    )

    # --- 編碼 ---
    X_tr, enc = encode_for_xgboost(train_df.drop(columns=["Revenue"]), fit=True)
    X_te, _   = encode_for_xgboost(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)

    # --- Optuna 調參（目標：y_train_ds）---
    print(f"\nOptuna {N_TRIALS} trials（目標：去季節化 Revenue）...")
    best_params, study, tune_time = tune_model(
        XGBoostModel, "XGBoost", X_tr, y_train_ds, n_trials=N_TRIALS
    )
    print(f"  最佳 CV RMSE: {study.best_value:,.0f}，耗時: {tune_time:.1f}s")
    print(f"  最佳參數: {best_params}")

    # --- 訓練 & 預測 ---
    model = XGBoostModel(params=best_params)
    model.fit(X_tr, y_train_ds)

    train_pred_ds = model.predict(X_tr)
    test_pred_ds  = model.predict(X_te)

    train_final = train_pred_ds + seasonal_train.values
    test_final  = test_pred_ds  + seasonal_test.values

    # --- 評估 ---
    train_m = evaluate(y_train, train_final)
    test_m  = evaluate(y_test,  test_final)

    sep = "-" * 65
    print(f"\n{'='*65}")
    print("STL + XGBoost 結果")
    print(sep)
    print(f"  [Train] R²={train_m['R2']:.4f}  MAE={train_m['MAE']:>10,.0f}"
          f"  RMSE={train_m['RMSE']:>10,.0f}  SMAPE={train_m['SMAPE']:.2f}%")
    print(f"  [Test ] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")
    print(f"\n純 XGBoost 基準（Test）")
    print(sep)
    print(f"  [Test ] R²={BASELINE['R2']:.4f}  MAE={BASELINE['MAE']:>10,.0f}"
          f"  RMSE={BASELINE['RMSE']:>10,.0f}  SMAPE={BASELINE['SMAPE']:.2f}%")
    delta_r2    = test_m["R2"]    - BASELINE["R2"]
    delta_mae   = test_m["MAE"]   - BASELINE["MAE"]
    delta_smape = test_m["SMAPE"] - BASELINE["SMAPE"]
    print(f"\n  ΔR²={delta_r2:+.4f}  ΔMAE={delta_mae:+,.0f}  ΔSMAPE={delta_smape:+.2f}%")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
