"""
論文完整架構：STL + Holt-Winters + ARIMA + XGBoost
步驟：
  1. STL(period=7) → seasonal_train + deseasonal_train
  2. Holt-Winters(seasonal_periods=7) 預測測試集季節值
  3. ARIMA(1,1,1) 擬合 deseasonal → in-sample 殘差 + 測試集線性預測
  4. XGBoost 以 ARIMA 殘差為目標訓練（捕捉 ARIMA 無法解釋的非線性部分）
  5. 最終 = HW_季節 + ARIMA_預測 + XGBoost_殘差預測
用法：python run_paper_method.py
"""
import sys
import io
import warnings
import pandas as pd
from dateutil.relativedelta import relativedelta
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, N_TRIALS
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.tuner import tune_model
from src.evaluator import evaluate

BASELINE_XGB = {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77}
BASELINE_STL = {"R2": 0.4759, "MAE": 38_358, "RMSE": 54_299, "SMAPE": 32.52}


def main():
    # --- 1. 資料載入與切分 ---
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_train  = train_df["Revenue"]
    y_test   = test_df["Revenue"]

    # --- 2. STL 分解 ---
    print("1. STL 分解（period=7）...")
    stl_result       = STL(y_train, period=7, robust=True).fit()
    seasonal_train   = pd.Series(stl_result.seasonal, index=train_df.index)
    deseasonal_train = y_train - seasonal_train
    print(f"   y_train std：{y_train.std():>10,.0f}")
    print(f"   de-seasonal std：{deseasonal_train.std():>10,.0f}")

    # --- 3. Holt-Winters 預測季節項 ---
    print("\n2. Holt-Winters（seasonal_periods=7）...")
    hw     = ExponentialSmoothing(seasonal_train, seasonal_periods=7, trend=None, seasonal='add')
    hw_fit = hw.fit(optimized=True)
    seasonal_test_hw = pd.Series(hw_fit.forecast(len(test_df)).values, index=test_df.index)
    print(f"   季節預測範圍：{seasonal_test_hw.min():+,.0f} ~ {seasonal_test_hw.max():+,.0f}")

    # --- 4. ARIMA(1,1,1) 擬合 de-seasonal ---
    print("\n3. ARIMA(1,1,1) 擬合 de-seasonal...")
    arima_fit     = ARIMA(deseasonal_train, order=(1, 1, 1)).fit()
    arima_fitted  = pd.Series(arima_fit.fittedvalues.values, index=deseasonal_train.index)
    # t=0 fittedvalue is NaN due to differencing → residual = 0
    arima_resid_train = (deseasonal_train - arima_fitted).fillna(0)
    arima_fc_test     = pd.Series(arima_fit.forecast(steps=len(test_df)).values, index=test_df.index)
    print(f"   de-seasonal std：      {deseasonal_train.std():>10,.0f}")
    print(f"   ARIMA 殘差 std：       {arima_resid_train.std():>10,.0f}")
    print(f"   AIC：{arima_fit.aic:.1f}")

    # --- 5. XGBoost on ARIMA residuals ---
    X_tr, enc = encode_for_xgboost(train_df.drop(columns=["Revenue"]), fit=True)
    X_te, _   = encode_for_xgboost(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)

    print(f"\n4. Optuna {N_TRIALS} trials（目標：ARIMA 殘差）...")
    best_params, study, tune_time = tune_model(
        XGBoostModel, "XGBoost", X_tr, arima_resid_train, n_trials=N_TRIALS
    )
    print(f"   最佳 CV RMSE：{study.best_value:,.0f}，耗時：{tune_time:.1f}s")
    print(f"   最佳參數：{best_params}")

    model = XGBoostModel(params=best_params)
    model.fit(X_tr, arima_resid_train)

    xgb_pred_train = model.predict(X_tr)
    xgb_pred_test  = model.predict(X_te)

    # --- 6. 組合最終預測 ---
    train_final = seasonal_train.values + arima_fitted.fillna(deseasonal_train).values + xgb_pred_train
    test_final  = seasonal_test_hw.values + arima_fc_test.values + xgb_pred_test

    # --- 7. 評估與比較 ---
    train_m = evaluate(y_train, train_final)
    test_m  = evaluate(y_test,  test_final)

    sep = "-" * 72
    print(f"\n{'='*72}")
    print("STL + Holt-Winters + ARIMA + XGBoost（論文完整架構）")
    print(sep)
    print(f"  [Train] R²={train_m['R2']:.4f}  MAE={train_m['MAE']:>10,.0f}"
          f"  RMSE={train_m['RMSE']:>10,.0f}  SMAPE={train_m['SMAPE']:.2f}%")
    print(f"  [Test ] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")
    print(f"\n── 比較（Test）──")
    print(f"  {'模型':<30}  R²      SMAPE")
    print(f"  {'-'*45}")
    print(f"  {'純 XGBoost':<30}  {BASELINE_XGB['R2']:.4f}  {BASELINE_XGB['SMAPE']:.2f}%")
    print(f"  {'STL + XGBoost':<30}  {BASELINE_STL['R2']:.4f}  {BASELINE_STL['SMAPE']:.2f}%")
    print(f"  {'STL+HW+ARIMA+XGBoost':<30}  {test_m['R2']:.4f}  {test_m['SMAPE']:.2f}%")
    delta_r2    = test_m["R2"]    - BASELINE_XGB["R2"]
    delta_smape = test_m["SMAPE"] - BASELINE_XGB["SMAPE"]
    print(f"\n  vs 純 XGBoost：ΔR²={delta_r2:+.4f}  ΔSMAPE={delta_smape:+.2f}%")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
