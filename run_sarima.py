"""
SARIMAX(1,1,1)(1,1,1)[7] + exogenous 特徵
使用與 XGBoost 相同的 14 個變數，但針對 SARIMAX 輸入格式做轉換：
  - 數值特徵（5）：StandardScaler
  - 類別特徵（7）：pd.get_dummies(drop_first=True) → one-hot 數值矩陣
  - Lag 特徵（2）：Revenue_Lag364 NaN → 訓練集均值；Revenue_Lag_Holiday_Pos NaN → 0
用法：python run_sarima.py
"""
import sys
import io
import warnings
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, CATEGORICAL_FEATURES, CONTROLLABLE_FEATURES
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features
from src.evaluator import evaluate

BASELINES = {
    "STL + XGBoost": {"R2": 0.4759, "MAE": 38_358, "RMSE": 54_299, "SMAPE": 32.52},
    "純 XGBoost":    {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77},
    "LightGBM":      {"R2": 0.430,  "MAE": 42_324, "RMSE": 56_634, "SMAPE": 37.31},
}

LAG_COLS = ["Revenue_Lag364", "Revenue_Lag_Holiday_Pos"]


def encode_for_sarimax(df_feat: pd.DataFrame, state: dict = None):
    """
    Returns (X_exog, state_dict).
    state=None  → fit mode (training set): fit scaler, record dummy columns.
    state=dict  → transform mode (test set): apply saved scaler/columns.
    All NaN are removed before returning.
    """
    df = df_feat.copy()

    # Lag columns NaN fill
    lag364_fill = state["lag364_fill"] if state else float(df["Revenue_Lag364"].mean())
    if "Revenue_Lag364" in df.columns:
        df["Revenue_Lag364"] = df["Revenue_Lag364"].fillna(lag364_fill)
    if "Revenue_Lag_Holiday_Pos" in df.columns:
        df["Revenue_Lag_Holiday_Pos"] = df["Revenue_Lag_Holiday_Pos"].fillna(0.0)

    # Numerical block: controllable rates/counts + lag cols
    num_cols = [c for c in CONTROLLABLE_FEATURES + LAG_COLS if c in df.columns]

    # Categorical block: one-hot encode
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    for col in cat_cols:
        df[col] = df[col].astype(str)
    dummies = pd.get_dummies(df[cat_cols], prefix_sep="_", drop_first=True).astype(float)

    if state:
        dummies = dummies.reindex(columns=state["dummy_cols"], fill_value=0.0)

    # Scale numerical
    scaler = state["scaler"] if state else StandardScaler()
    num_arr = df[num_cols].to_numpy(dtype=float)
    num_scaled = scaler.fit_transform(num_arr) if state is None else scaler.transform(num_arr)
    num_df = pd.DataFrame(num_scaled, index=df.index, columns=num_cols)

    X = pd.concat([num_df, dummies], axis=1)

    new_state = state or {
        "scaler": scaler,
        "dummy_cols": dummies.columns.tolist(),
        "lag364_fill": lag364_fill,
    }
    return X, new_state


def main():
    # --- 資料載入與切分 ---
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_train  = train_df["Revenue"]
    y_test   = test_df["Revenue"]

    print(f"Train: {train_df.index[0].date()} ~ {train_df.index[-1].date()}  ({len(train_df)} days)")
    print(f"Test : {test_df.index[0].date()} ~ {test_df.index[-1].date()}  ({len(test_df)} days)")

    # --- 特徵編碼 ---
    X_train, state = encode_for_sarimax(train_df.drop(columns=["Revenue"]))
    X_test,  _     = encode_for_sarimax(test_df.drop(columns=["Revenue"]), state=state)
    print(f"\n特徵維度：X_train={X_train.shape}，X_test={X_test.shape}")
    assert X_train.isna().sum().sum() == 0, "X_train contains NaN"
    assert X_test.isna().sum().sum() == 0,  "X_test contains NaN"
    print(f"  NaN 檢查通過")

    # --- SARIMAX 擬合 ---
    print(f"\nSARIMAX(1,1,1)(1,1,1)[7] 擬合中（可能需要數分鐘）...")
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        trend="n",
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    result = model.fit(disp=False)
    print(f"  AIC：{result.aic:.1f}   BIC：{result.bic:.1f}")

    # --- 訓練集 fitted values ---
    fitted_train = result.fittedvalues
    # 前幾筆因差分初始化可能 NaN，排除後再評估
    valid = ~np.isnan(fitted_train.values)
    train_m = evaluate(y_train.values[valid], fitted_train.values[valid])
    if valid.sum() < len(y_train):
        print(f"  ※ 訓練集前 {(~valid).sum()} 筆因差分初始化跳過")

    # --- 測試集預測 ---
    forecast_arr = result.forecast(steps=len(test_df), exog=X_test)
    test_m = evaluate(y_test.values, np.asarray(forecast_arr))

    # --- 輸出結果 ---
    sep = "-" * 72
    print(f"\n{'='*72}")
    print("SARIMAX(1,1,1)(1,1,1)[7] 結果")
    print(sep)
    print(f"  [Train] R²={train_m['R2']:.4f}  MAE={train_m['MAE']:>10,.0f}"
          f"  RMSE={train_m['RMSE']:>10,.0f}  SMAPE={train_m['SMAPE']:.2f}%")
    print(f"  [Test ] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")

    print(f"\n── 比較（Test）──")
    print(f"  {'模型':<32}  {'R²':>7}  {'SMAPE':>8}")
    print(f"  {'-'*52}")
    print(f"  {'SARIMAX(1,1,1)(1,1,1)[7]':<32}  {test_m['R2']:>7.4f}  {test_m['SMAPE']:>7.2f}%")
    for name, b in BASELINES.items():
        print(f"  {name:<32}  {b['R2']:>7.4f}  {b['SMAPE']:>7.2f}%")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
