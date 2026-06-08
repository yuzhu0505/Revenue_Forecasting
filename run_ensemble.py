"""
run_ensemble.py — XGBoost + RF 加權平均 ensemble
用 out-of-fold（OOF）找最佳權重 w，雙目標掃描（RMSE / SMAPE）。

ensemble: pred = w · XGB + (1−w) · RF   （w = XGBoost 權重）

執行：python run_ensemble.py
"""
import sys
import io
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dateutil.relativedelta import relativedelta
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

from src.config import DATA_END, FEATURE_COLS, MODELS_DIR, FIGURES_DIR, CV_N_SPLITS
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features, encode_for_xgboost, encode_for_rf,
)
from src.models.xgboost_model import XGBoostModel
from src.models.rf_model import RandomForestModel
from src.models.base_model import BaseModel
from src.evaluator import evaluate, smape


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# ── 1. 資料與超參數 ───────────────────────────────────────────────────────────
df = add_temporal_features(load_and_prepare())
feat_cols = [c for c in FEATURE_COLS if c in df.columns]

test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_df = df.loc[:test_start - pd.Timedelta(days=1)]
test_df  = df.loc[test_start:]
y_train = train_df["Revenue"]
y_test  = test_df["Revenue"]

xgb_params = BaseModel.load(MODELS_DIR / "XGBoost_best.pkl").params
rf_params  = BaseModel.load(MODELS_DIR / "RandomForest_best.pkl").params

print(f"\n{'='*64}")
print(f"Ensemble: w·XGBoost + (1−w)·RF")
print(f"Train: {len(train_df)} 天  Test: {len(test_df)} 天")
print(f"{'='*64}\n")


# ── 2. OOF 預測 ───────────────────────────────────────────────────────────────
print("產生 OOF 預測中（TimeSeriesSplit 5 折）...")
tscv = TimeSeriesSplit(n_splits=CV_N_SPLITS)
xgb_oof = np.full(len(train_df), np.nan)
rf_oof  = np.full(len(train_df), np.nan)

for train_idx, val_idx in tscv.split(train_df):
    tr = train_df.iloc[train_idx]
    val = train_df.iloc[val_idx]
    y_tr = y_train.iloc[train_idx]

    # XGBoost（含 IsActivity 特徵，不加 sample_weight）
    X_tr, enc = encode_for_xgboost(tr[feat_cols], fit=True)
    X_val, _  = encode_for_xgboost(val[feat_cols], encoder=enc, fit=False)
    mx = XGBoostModel(params=xgb_params).fit(X_tr, y_tr)
    xgb_oof[val_idx] = mx.predict(X_val)

    # RF（drop IsActivity，加 sample_weight 活動日 3x）
    X_tr_rf = encode_for_rf(tr[feat_cols])
    X_val_rf = encode_for_rf(val[feat_cols])
    sw = np.where(tr["IsActivity"].values == 1, 3.0, 1.0) \
        if "IsActivity" in tr.columns else None
    mr = RandomForestModel(params=rf_params).fit(X_tr_rf, y_tr, sample_weight=sw)
    rf_oof[val_idx] = mr.predict(X_val_rf)

mask = ~np.isnan(xgb_oof)
y_oof = y_train.values[mask]
xgb_o = xgb_oof[mask]
rf_o  = rf_oof[mask]
print(f"OOF 樣本數：{mask.sum()} / {len(train_df)}（前段無 OOF 屬正常）\n")


# ── 3. 掃描 w ─────────────────────────────────────────────────────────────────
ws = np.arange(0.0, 1.0001, 0.02)
oof_rmse = np.array([_rmse(y_oof, w * xgb_o + (1 - w) * rf_o) for w in ws])
oof_smape = np.array([smape(y_oof, w * xgb_o + (1 - w) * rf_o) for w in ws])

w_rmse  = float(ws[np.argmin(oof_rmse)])
w_smape = float(ws[np.argmin(oof_smape)])

print(f"OOF 掃描結果：")
print(f"  最小化 RMSE 的 w = {w_rmse:.2f}  (OOF RMSE={oof_rmse.min():,.0f})")
print(f"  最小化 SMAPE 的 w = {w_smape:.2f}  (OOF SMAPE={oof_smape.min():.2f}%)")
print(f"  (w = XGBoost 權重；w=1 純 XGB，w=0 純 RF)\n")


# ── 4. 套用到 test ────────────────────────────────────────────────────────────
# 全 train 重新 fit
X_tr_full, enc_full = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te_xgb, _ = encode_for_xgboost(test_df[feat_cols], encoder=enc_full, fit=False)
xgb_full = XGBoostModel(params=xgb_params).fit(X_tr_full, y_train)
xgb_test = xgb_full.predict(X_te_xgb)

X_tr_rf_full = encode_for_rf(train_df[feat_cols])
X_te_rf = encode_for_rf(test_df[feat_cols])
sw_full = np.where(train_df["IsActivity"].values == 1, 3.0, 1.0) \
    if "IsActivity" in train_df.columns else None
rf_full = RandomForestModel(params=rf_params).fit(X_tr_rf_full, y_train, sample_weight=sw_full)
rf_test = rf_full.predict(X_te_rf)


def _report(name, pred):
    m = evaluate(y_test, pred)
    print(f"  {name:<28} MAE={m['MAE']:>9,.0f}  RMSE={m['RMSE']:>9,.0f}  "
          f"SMAPE={m['SMAPE']:>6.2f}%  R²={m['R2']:.4f}")
    return m


print(f"{'='*64}")
print("Test 結果對照：")
print(f"{'='*64}")
_report("XGBoost (單模型)", xgb_test)
_report("RandomForest (單模型)", rf_test)
print("-" * 64)
_report(f"Ensemble w={w_rmse:.2f} (OOF min RMSE)", w_rmse * xgb_test + (1 - w_rmse) * rf_test)
m_eq = _report("Ensemble w=0.50 (等權)", 0.5 * xgb_test + 0.5 * rf_test)
print(f"{'='*64}\n")


# ── 4b. In-sample 找 w（全 train，對照 OOF）──────────────────────────────────
xgb_train_pred = xgb_full.predict(X_tr_full)
rf_train_pred = rf_full.predict(X_tr_rf_full)
is_rmse  = np.array([_rmse(y_train, w * xgb_train_pred + (1 - w) * rf_train_pred) for w in ws])
is_smape = np.array([smape(y_train, w * xgb_train_pred + (1 - w) * rf_train_pred) for w in ws])
w_is_rmse  = float(ws[np.argmin(is_rmse)])
w_is_smape = float(ws[np.argmin(is_smape)])

print("In-sample（全 train）找 w：")
print(f"  最小化 in-sample RMSE 的 w = {w_is_rmse:.2f}")
print(f"  最小化 in-sample SMAPE 的 w = {w_is_smape:.2f}")
m_is = evaluate(y_test, w_is_rmse * xgb_test + (1 - w_is_rmse) * rf_test)
print(f"  → 套到 test (w={w_is_rmse:.2f}): "
      f"RMSE={m_is['RMSE']:,.0f}  SMAPE={m_is['SMAPE']:.2f}%  R²={m_is['R2']:.4f}\n")

print(f"{'='*64}")
print("三種找 w 方法彙整（XGBoost 權重 w）：")
print(f"  OOF       : w={w_rmse:.2f}(RMSE) / {w_smape:.2f}(SMAPE)")
print(f"  In-sample : w={w_is_rmse:.2f}(RMSE) / {w_is_smape:.2f}(SMAPE)")
print(f"  等權      : w=0.50  → test RMSE={m_eq['RMSE']:,.0f} SMAPE={m_eq['SMAPE']:.2f}%")
print(f"{'='*64}\n")


# ── 5. 畫圖 ───────────────────────────────────────────────────────────────────
out_dir = FIGURES_DIR / "ensemble"
out_dir.mkdir(parents=True, exist_ok=True)

fig, ax1 = plt.subplots(figsize=(10, 6))
color1, color2 = "steelblue", "tomato"

ax1.plot(ws, oof_rmse, color=color1, marker="o", ms=3, label="OOF RMSE")
ax1.set_xlabel("w  (XGBoost weight;  w=1 pure XGB,  w=0 pure RF)", fontsize=11)
ax1.set_ylabel("OOF RMSE", color=color1, fontsize=11)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.axvline(w_rmse, color=color1, ls="--", alpha=0.7)

ax2 = ax1.twinx()
ax2.plot(ws, oof_smape, color=color2, marker="s", ms=3, label="OOF SMAPE")
ax2.set_ylabel("OOF SMAPE (%)", color=color2, fontsize=11)
ax2.tick_params(axis="y", labelcolor=color2)
ax2.axvline(w_smape, color=color2, ls="--", alpha=0.7)

ax1.set_title(f"Ensemble weight scan (OOF)\n"
              f"min RMSE @ w={w_rmse:.2f}   |   min SMAPE @ w={w_smape:.2f}",
              fontsize=12)
fig.tight_layout()
fig.savefig(out_dir / "w_scan.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"[圖] 權重掃描曲線 → {out_dir / 'w_scan.png'}")


# ── 6. 預測對比圖 ─────────────────────────────────────────────────────────────
ens_test = 0.5 * xgb_test + 0.5 * rf_test
ens_train = 0.5 * xgb_train_pred + 0.5 * rf_train_pred  # xgb/rf_train_pred 已於 4b 算

_m_xgb = evaluate(y_test, xgb_test)
_m_rf  = evaluate(y_test, rf_test)
_m_ens = evaluate(y_test, ens_test)

# 圖 1：test 期間四線對比
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(test_df.index, y_test.values, color="steelblue", linewidth=1.4,
        marker="o", markersize=3, label="Actual", zorder=5)
ax.plot(test_df.index, xgb_test, color="orange", linewidth=0.9, ls="--", alpha=0.6,
        label=f"XGBoost (SMAPE={_m_xgb['SMAPE']:.2f}%)")
ax.plot(test_df.index, rf_test, color="green", linewidth=0.9, ls="--", alpha=0.6,
        label=f"RandomForest (SMAPE={_m_rf['SMAPE']:.2f}%)")
ax.plot(test_df.index, ens_test, color="red", linewidth=1.6,
        label=f"Ensemble 0.5 (SMAPE={_m_ens['SMAPE']:.2f}%)", zorder=4)
ax.set_title("Ensemble vs Single Models — Testing Period", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Revenue (NTD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.xticks(rotation=45)
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
fig.tight_layout()
fig.savefig(out_dir / "testing.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"[圖] Test 預測對比 → {out_dir / 'testing.png'}")

# 圖 2：train 尾 90 天 → test 銜接（Ensemble）
TAIL = 90
tail = train_df.iloc[-TAIL:]
tail_ens = ens_train[-TAIL:]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(tail.index, tail["Revenue"].values, color="steelblue", linewidth=0.9,
        label="Actual (Train tail)", alpha=0.85)
ax.plot(tail.index, tail_ens, color="orange", linewidth=0.9,
        label="Ensemble (Train tail)", alpha=0.85)
ax.plot(test_df.index, y_test.values, color="green", linewidth=1.0,
        label="Actual (Test)", alpha=0.9)
ax.plot(test_df.index, ens_test, color="red", linewidth=1.2,
        label="Ensemble (Test)", alpha=0.9)
ax.axvline(test_df.index[0], color="gray", ls="--", linewidth=1.2, label="Train/Test Split")
ax.set_title("Ensemble 0.5 — Train Tail → Test Transition", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Revenue (NTD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
plt.xticks(rotation=45)
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
fig.tight_layout()
fig.savefig(out_dir / "transition.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"[圖] 銜接圖 → {out_dir / 'transition.png'}")
