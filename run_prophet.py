"""
Prophet 版本：把每種 HolidayTag 當成獨立假日效應建模，
搭配 6 個 regressor（5 個可控房價/庫存 + Revenue_Lag364）。
核心優勢：不受葉節點平均值限制，可學到分佈外的春節高峰。
用法：python run_prophet.py
"""
import sys
import io
import warnings
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

from src.config import DATA_END
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features
from src.evaluator import evaluate

BASELINES = {
    "STL + XGBoost": {"R2": 0.4759, "MAE": 38_358, "RMSE": 54_299, "SMAPE": 32.52},
    "純 XGBoost":    {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77},
    "LightGBM":      {"R2": 0.430,  "MAE": 42_324, "RMSE": 56_634, "SMAPE": 37.31},
}

REGRESSORS = [
    "AverageRate", "MinimumRate", "MaximumRate",
    "StopSellCount", "AvailableQuantity",
    "Revenue_Lag364",
]


def build_holiday_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert non-zero HolidayTag values to Prophet holiday DataFrame."""
    raw = pd.to_numeric(df["HolidayTag"], errors="coerce").fillna(0)
    unique_tags = sorted(raw.unique())
    parts = []
    for tag in unique_tags:
        if tag == 0:
            continue
        dates = df.index[raw == tag]
        parts.append(pd.DataFrame({
            "holiday": f"holiday_{int(tag)}",
            "ds": pd.to_datetime(dates),
            "lower_window": 0,
            "upper_window": 0,
        }))
    if not parts:
        return pd.DataFrame(columns=["holiday", "ds"])
    return pd.concat(parts, ignore_index=True)


def to_prophet_df(df: pd.DataFrame, y_col: str = None, lag_fill: float = None) -> pd.DataFrame:
    """
    Convert date-indexed DataFrame to Prophet format.
    ds = index; y = Revenue (optional, for training); regressors as columns.
    Revenue_Lag364 NaN → lag_fill (training mean).
    """
    out = pd.DataFrame({"ds": df.index})
    if y_col and y_col in df.columns:
        out["y"] = df[y_col].values

    for col in REGRESSORS:
        if col in df.columns:
            vals = df[col].copy()
            if col == "Revenue_Lag364" and lag_fill is not None:
                vals = vals.fillna(lag_fill)
            out[col] = vals.values
        else:
            out[col] = 0.0

    return out.reset_index(drop=True)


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

    # --- 節假日 DataFrame（從全量資料提取）---
    holiday_df = build_holiday_df(df)
    print(f"\n節假日類型（HolidayTag）：{sorted(holiday_df['holiday'].unique())}")
    print(f"節假日天數合計：{len(holiday_df)}")

    # --- Lag NaN 填補基準（訓練集均值）---
    lag_fill = float(train_df["Revenue_Lag364"].mean())

    # --- Prophet DataFrames ---
    df_train_p = to_prophet_df(train_df, y_col="Revenue", lag_fill=lag_fill)
    df_test_p  = to_prophet_df(test_df,  y_col=None,      lag_fill=lag_fill)

    assert df_train_p[REGRESSORS].isna().sum().sum() == 0, "train NaN"
    assert df_test_p[REGRESSORS].isna().sum().sum() == 0,  "test NaN"

    # --- 建立並訓練 Prophet 模型 ---
    print("\nProphet 擬合中...")
    m = Prophet(
        holidays=holiday_df,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="additive",
        uncertainty_samples=0,
    )
    for col in REGRESSORS:
        m.add_regressor(col)

    m.fit(df_train_p)
    print("  完成")

    # --- 訓練集 fitted values ---
    fitted = m.predict(df_train_p)
    yhat_train = np.maximum(fitted["yhat"].values, 0)
    train_m = evaluate(y_train.values, yhat_train)

    # --- 測試集預測 ---
    forecast = m.predict(df_test_p)
    yhat_test = np.maximum(forecast["yhat"].values, 0)
    test_m = evaluate(y_test.values, yhat_test)

    # --- 輸出結果 ---
    sep = "-" * 72
    print(f"\n{'='*72}")
    print("Prophet（HolidayTag 假日 + 6 regressors）結果")
    print(sep)
    print(f"  [Train] R²={train_m['R2']:.4f}  MAE={train_m['MAE']:>10,.0f}"
          f"  RMSE={train_m['RMSE']:>10,.0f}  SMAPE={train_m['SMAPE']:.2f}%")
    print(f"  [Test ] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")

    print(f"\n── 比較（Test）──")
    print(f"  {'模型':<36}  {'R²':>7}  {'MAE':>10}  {'SMAPE':>8}")
    print(f"  {'-'*65}")
    print(f"  {'Prophet':<36}  {test_m['R2']:>7.4f}  {test_m['MAE']:>10,.0f}  {test_m['SMAPE']:>7.2f}%")
    for name, b in BASELINES.items():
        print(f"  {name:<36}  {b['R2']:>7.4f}  {b['MAE']:>10,.0f}  {b['SMAPE']:>7.2f}%")
    print(f"{'='*72}\n")


if __name__ == "__main__":
    main()
