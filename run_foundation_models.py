"""
零樣本基礎時間序列模型測試：Amazon Chronos + Google TimesFM
單變量（只用 Revenue 歷史序列），與 XGBoost baseline 比較。
"""
import sys, io, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dateutil.relativedelta import relativedelta
from sklearn.metrics import r2_score

from src.config import DATA_END, FEATURE_COLS, MODELS_DIR, FIGURES_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.evaluator import smape

# ── 資料 ─────────────────────────────────────────────────────────────
raw = load_and_prepare()
df  = add_temporal_features(raw)
test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_df   = df.loc[:test_start - pd.Timedelta(days=1)]
test_df    = df.loc[test_start:]

context_values = train_df["Revenue"].values.astype(float)
y_test         = test_df["Revenue"].values.astype(float)
HORIZON        = len(test_df)  # 89 天
print(f"Context 長度：{len(context_values)} 天，預測長度：{HORIZON} 天")

# ── XGBoost baseline（從 pkl 載入）───────────────────────────────────
feat_cols = [c for c in FEATURE_COLS if c in train_df.columns]
X_tr, enc = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te, _   = encode_for_xgboost(test_df[feat_cols], encoder=enc, fit=False)
p_xgb = XGBoostModel.load(MODELS_DIR / "XGBoost_best.pkl").predict(X_te)

results = {"XGBoost (baseline)": p_xgb}

# ── Chronos ──────────────────────────────────────────────────────────
print("\n[Chronos] 載入模型（首次執行會下載 ~300MB）...")
try:
    import torch
    from chronos import ChronosPipeline

    pipeline = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-small",
        device_map="cpu",
        dtype=torch.float32,
    )
    context_tensor = torch.tensor(context_values, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        forecast = pipeline.predict(context_tensor, prediction_length=HORIZON,
                                    limit_prediction_length=False)
    # forecast shape: (batch=1, num_samples=20, horizon) → 取 batch 0，再取樣本中位數
    p_chronos = np.quantile(forecast[0].numpy(), 0.5, axis=0)  # shape: (horizon,)
    results["Chronos-T5-Small"] = p_chronos
    print(f"[Chronos] 完成，SMAPE={smape(y_test, p_chronos):.2f}%")
except Exception as e:
    print(f"[Chronos] 失敗：{e}")

# ── TimesFM ──────────────────────────────────────────────────────────
print("\n[TimesFM] 載入模型（首次執行會下載 ~800MB）...")
try:
    from timesfm import TimesFM_2p5_200M_torch, ForecastConfig

    tfm = TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
    )
    # compile() 必須在 forecast() 前呼叫
    forecast_cfg = ForecastConfig(
        max_horizon=HORIZON,
        per_core_batch_size=1,
    )
    tfm.compile(forecast_cfg)
    # TimesFM patch_size=32 → context 長度需能被 32 整除；不足則在開頭補 0
    patch_size = 32
    pad_len = (patch_size - len(context_values) % patch_size) % patch_size
    ctx_tfm = np.pad(context_values, (pad_len, 0), constant_values=0.0)
    # forecast(horizon, inputs) → (point_forecast, quantile_forecast)
    point_forecast, _ = tfm.forecast(
        horizon=HORIZON,
        inputs=[ctx_tfm],
    )
    p_timesfm = np.array(point_forecast[0])
    if len(p_timesfm) > HORIZON:
        p_timesfm = p_timesfm[-HORIZON:]
    results["TimesFM-2.5-200M"] = p_timesfm
    print(f"[TimesFM] 完成，SMAPE={smape(y_test, p_timesfm):.2f}%")
except Exception as e:
    import traceback
    print(f"[TimesFM] 失敗：{e}")
    traceback.print_exc()

# ── 結果對照表 ────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"{'模型':<25} {'SMAPE':>8}  {'RMSE':>10}  {'R²':>7}")
print("-" * 55)
for name, preds in results.items():
    s  = smape(y_test, preds)
    rm = np.sqrt(np.mean((preds - y_test) ** 2))
    r2 = r2_score(y_test, preds)
    print(f"{name:<25} {s:>7.2f}%  {rm:>10,.0f}  {r2:>7.4f}")
print("=" * 55)

# ── 預測圖 ────────────────────────────────────────────────────────────
colors = ["steelblue", "tomato", "seagreen", "orange", "purple"]
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(test_df.index, y_test, color="steelblue", linewidth=1.5,
        label="Actual", marker="o", markersize=2)

color_iter = iter(["tomato", "seagreen", "orange", "purple"])
for name, preds in results.items():
    if name == "XGBoost (baseline)":
        c = "tomato"
    else:
        c = next(color_iter, "gray")
    s  = smape(y_test, preds)
    r2 = r2_score(y_test, preds)
    ax.plot(test_df.index, preds, color=c, linewidth=1.0,
            label=f"{name} (SMAPE={s:.2f}%, R²={r2:.3f})",
            marker="o", markersize=2, linestyle="--" if name != "XGBoost (baseline)" else "-")

ax.set_title("基礎時間序列模型 vs XGBoost：2026 年 2–4 月預測比較", fontsize=12)
ax.set_xlabel("Date"); ax.set_ylabel("Revenue (NTD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.xticks(rotation=45)
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.tight_layout()

out = FIGURES_DIR / "foundation_models.png"
fig.savefig(out, dpi=150)
plt.close()
print(f"\n圖存至 {out}")
