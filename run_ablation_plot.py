"""
針對「刪3加馬拉松」組合重跑 XGBoost 並輸出預測圖，
存至 outputs/figures/XGBoost_ablation/ 供與基準比較。
"""
import sys, io, warnings
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from pathlib import Path
from dateutil.relativedelta import relativedelta
from src.config import DATA_END, N_TRIALS, RANDOM_STATE, FIGURES_DIR, FEATURE_COLS
from src.data_loader import load_and_prepare
import src.feature_engineering as fe
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.tuner import tune_model
from src.evaluator import evaluate
from src.visualizer import plot_transition, plot_testing_only, plot_residuals

# 刪三個弱活動，加馬拉松
fe._POSITIVE_ACTIVITIES = {
    "澎湖縣演藝廳春節公演",
    "澎湖國際海上花火節",
    "澎湖國際鐵人三項賽",
    "菊島澎湖跨海馬拉松",
}

OUT_DIR = FIGURES_DIR / "XGBoost_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

raw_df     = load_and_prepare()
df         = add_temporal_features(raw_df)
test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_df   = df.loc[:test_start - pd.Timedelta(days=1)]
test_df    = df.loc[test_start:]
y_train    = train_df["Revenue"]
y_test     = test_df["Revenue"]

feat_cols     = [c for c in FEATURE_COLS if c in train_df.columns]
X_tr, enc     = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te, _       = encode_for_xgboost(test_df[feat_cols], encoder=enc, fit=False)

print("Optuna 調參中...")
best_params, study, tune_time = tune_model(
    XGBoostModel, "XGBoost", X_tr, y_train,
    n_trials=N_TRIALS, seed=RANDOM_STATE,
)
print(f"最佳 CV RMSE: {study.best_value:,.0f}，耗時: {tune_time:.1f}s")

model = XGBoostModel(params=best_params)
model.fit(X_tr, y_train)

train_preds = model.predict(X_tr)
test_preds  = model.predict(X_te)
metrics     = evaluate(y_test, test_preds)

print(f"[Test] SMAPE={metrics['SMAPE']:.2f}%  R²={metrics['R2']:.4f}")

plot_transition(train_df, train_preds, test_df, test_preds, OUT_DIR, "XGBoost_ablation")
plot_testing_only(test_df, test_preds, metrics["SMAPE"], OUT_DIR, "XGBoost_ablation")
plot_residuals(test_df, test_preds, OUT_DIR, "XGBoost_ablation")

print(f"\n圖片已存至 {OUT_DIR}")
print(f"基準圖位於   {FIGURES_DIR / 'XGBoost'}")
