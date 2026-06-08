"""
run_ensemble3.py — XGBoost + RF + LightGBM 三模型加權平均
直接 load 已訓練的 .pkl，用 in-sample SMAPE 網格掃描找最佳 (w_xgb, w_rf, w_lgb)。
不重新訓練。

執行：python run_ensemble3.py
"""
import sys
import io
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, FEATURE_COLS, MODELS_DIR, FIGURES_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features,
    encode_for_xgboost,
    encode_for_lgbm,
    encode_for_rf,
    encode_for_catboost,
)
from src.models.base_model import BaseModel
from src.evaluator import evaluate, smape


# ── 1. 資料 ──────────────────────────────────────────────────────────────────
df = add_temporal_features(load_and_prepare())
feat_cols = [c for c in FEATURE_COLS if c in df.columns]

test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_df = df.loc[:test_start - pd.Timedelta(days=1)]
test_df  = df.loc[test_start:]
y_train  = train_df["Revenue"]
y_test   = test_df["Revenue"]

print(f"\n{'='*64}")
print("3-Model Ensemble: XGBoost + RF + LightGBM（in-sample 找 w）")
print(f"Train: {len(train_df)} 天  Test: {len(test_df)} 天")
print(f"{'='*64}\n")


# ── 2. 載入模型（不重新訓練）─────────────────────────────────────────────────
xgb_model = BaseModel.load(MODELS_DIR / "XGBoost_best.pkl")
rf_model  = BaseModel.load(MODELS_DIR / "RandomForest_best.pkl")
lgb_model = BaseModel.load(MODELS_DIR / "LightGBM_best.pkl")
print("已載入 XGBoost / RandomForest / LightGBM .pkl\n")


# ── 3. 編碼 ──────────────────────────────────────────────────────────────────
X_tr_xgb, enc_xgb = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te_xgb, _       = encode_for_xgboost(test_df[feat_cols],  encoder=enc_xgb, fit=False)

X_tr_rf = encode_for_rf(train_df[feat_cols])
X_te_rf = encode_for_rf(test_df[feat_cols])

X_tr_lgb, enc_lgb = encode_for_lgbm(train_df[feat_cols], fit=True)
X_te_lgb, _       = encode_for_lgbm(test_df[feat_cols],  encoder=enc_lgb, fit=False)


# ── 4. 預測 ──────────────────────────────────────────────────────────────────
xgb_train = xgb_model.predict(X_tr_xgb)
xgb_test  = xgb_model.predict(X_te_xgb)

rf_train  = rf_model.predict(X_tr_rf)
rf_test   = rf_model.predict(X_te_rf)

lgb_train = lgb_model.predict(X_tr_lgb)
lgb_test  = lgb_model.predict(X_te_lgb)

y_tr = y_train.values


# ── 5. In-sample 網格掃描（步長 0.05）────────────────────────────────────────
print("In-sample 網格掃描中（步長 0.05，約 231 組合）...")
step = 0.05
results = []
for w1 in np.arange(0.0, 1.0 + step, step):          # XGB 權重
    for w2 in np.arange(0.0, 1.0 - w1 + step, step): # RF  權重
        w3 = round(1.0 - w1 - w2, 6)                 # LGB 權重
        if w3 < -1e-9:
            continue
        w3 = max(w3, 0.0)
        pred_tr = w1 * xgb_train + w2 * rf_train + w3 * lgb_train
        s = smape(y_tr, pred_tr)
        results.append((round(w1, 4), round(w2, 4), round(w3, 4), s))

results.sort(key=lambda x: x[3])
w1_best, w2_best, w3_best, best_is_smape = results[0]

print(f"In-sample 最優：w_xgb={w1_best:.2f}, w_rf={w2_best:.2f}, w_lgb={w3_best:.2f}"
      f"  (Train SMAPE={best_is_smape:.2f}%)\n")

# Top 5 for reference
print("Top 5 in-sample 組合：")
for r in results[:5]:
    print(f"  w_xgb={r[0]:.2f}  w_rf={r[1]:.2f}  w_lgb={r[2]:.2f}  → Train SMAPE={r[3]:.2f}%")
print()


# ── 6. Test 結果對比 ──────────────────────────────────────────────────────────
def _report(name, pred):
    m = evaluate(y_test, pred)
    print(f"  {name:<38} SMAPE={m['SMAPE']:>6.2f}%  R²={m['R2']:.4f}"
          f"  MAE={m['MAE']:>9,.0f}  RMSE={m['RMSE']:>9,.0f}")
    return m


combos = [
    ("純 XGBoost (1.00, 0.00, 0.00)",
     1.0 * xgb_test + 0.0 * rf_test + 0.0 * lgb_test),
    ("等權 3-model (0.33, 0.33, 0.33)",
     (xgb_test + rf_test + lgb_test) / 3),
    ("2-model 等權 XGB+RF (0.50, 0.50, 0.00)",
     0.5 * xgb_test + 0.5 * rf_test),
    ("2-model 等權 XGB+LGB (0.50, 0.00, 0.50)",
     0.5 * xgb_test + 0.5 * lgb_test),
    (f"In-sample 最優 ({w1_best:.2f}, {w2_best:.2f}, {w3_best:.2f})",
     w1_best * xgb_test + w2_best * rf_test + w3_best * lgb_test),
]

print(f"{'='*64}")
print("Test 結果對照：")
print(f"{'='*64}")
for name, pred in combos:
    _report(name, pred)
print(f"{'='*64}\n")


# ── 7. XGB + LGB + CatBoost Ensemble ─────────────────────────────────────────
print(f"\n{'='*64}")
print("XGB + LGB + CatBoost Ensemble（in-sample 找 w）")
print(f"{'='*64}\n")

cat_model = BaseModel.load(MODELS_DIR / "CatBoost_best.pkl")

X_tr_cat = encode_for_catboost(train_df[feat_cols])
X_te_cat = encode_for_catboost(test_df[feat_cols])
cat_train = cat_model.predict(X_tr_cat)
cat_test  = cat_model.predict(X_te_cat)

m_cat = evaluate(y_test, cat_test)
print(f"  CatBoost 單模型: Train SMAPE={smape(y_tr, cat_train):.2f}%  "
      f"Test SMAPE={m_cat['SMAPE']:.2f}%  R²={m_cat['R2']:.4f}\n")

print("In-sample 網格掃描中（XGB+LGB+CAT，步長 0.05）...")
results_cat = []
for w1 in np.arange(0.0, 1.0 + step, step):           # XGB
    for w2 in np.arange(0.0, 1.0 - w1 + step, step):  # LGB
        w3 = round(1.0 - w1 - w2, 6)                  # CAT
        if w3 < -1e-9:
            continue
        w3 = max(w3, 0.0)
        s = smape(y_tr, w1 * xgb_train + w2 * lgb_train + w3 * cat_train)
        results_cat.append((round(w1, 4), round(w2, 4), round(w3, 4), s))

results_cat.sort(key=lambda x: x[3])
c1, c2, c3, best_is_cat = results_cat[0]

print(f"In-sample 最優：w_xgb={c1:.2f}, w_lgb={c2:.2f}, w_cat={c3:.2f}"
      f"  (Train SMAPE={best_is_cat:.2f}%)\n")

print("Top 5 in-sample 組合（XGB+LGB+CAT）：")
for r in results_cat[:5]:
    print(f"  w_xgb={r[0]:.2f}  w_lgb={r[1]:.2f}  w_cat={r[2]:.2f}  → Train SMAPE={r[3]:.2f}%")
print()

combos_cat = [
    ("純 XGBoost (1.00, 0.00, 0.00)",
     xgb_test),
    ("等權 XGB+LGB+CAT (0.33, 0.33, 0.33)",
     (xgb_test + lgb_test + cat_test) / 3),
    (f"In-sample 最優 ({c1:.2f}, {c2:.2f}, {c3:.2f})",
     c1 * xgb_test + c2 * lgb_test + c3 * cat_test),
]

print(f"{'='*64}")
print("Test 結果對照（XGB+LGB+CAT）：")
print(f"{'='*64}")
for name, pred in combos_cat:
    _report(name, pred)
print(f"{'='*64}\n")
