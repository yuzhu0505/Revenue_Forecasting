"""
只重跑 SHAP 分析，不重新訓練模型。
用法：
  python run_shap_only.py XGBoost
  python run_shap_only.py all
  python run_shap_only.py XGBoost --dates 2023-01-27 2024-02-12 2025-01-30 2026-02-18
"""
import sys
import io
import argparse
import warnings
import pandas as pd
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features, encode_for_xgboost,
    encode_for_lgbm, encode_for_catboost,
)
from src.models.base_model import BaseModel
from src.interpretability import run_shap_analysis

ENCODE_FN = {
    "XGBoost":  encode_for_xgboost,
    "LightGBM": encode_for_lgbm,
    "CatBoost": encode_for_catboost,
}


def run_one(target_model: str, specific_dates: list = None):
    assert target_model in ENCODE_FN, f"Unknown model: {target_model}"
    encode_fn = ENCODE_FN[target_model]

    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_train = train_df["Revenue"]
    y_test  = test_df["Revenue"]

    if target_model in ("XGBoost", "LightGBM"):
        X_tr, enc = encode_fn(train_df.drop(columns=["Revenue"]), fit=True)
        X_te, _   = encode_fn(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)
    else:  # CatBoost
        X_tr = encode_fn(train_df.drop(columns=["Revenue"]))
        X_te = encode_fn(test_df.drop(columns=["Revenue"]))

    pkl_path = MODELS_DIR / f"{target_model}_best.pkl"
    print(f"[SHAP] 載入模型：{pkl_path}")
    model = BaseModel.load(pkl_path)

    # Restrict to the feature set the model was trained on (handles version mismatches)
    if model.feature_names:
        X_tr = X_tr[model.feature_names]
        X_te = X_te[model.feature_names]

    run_shap_analysis(model, target_model, X_tr, X_te, y_train, y_test, FIGURES_DIR, RESULTS_DIR,
                      specific_dates=specific_dates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="XGBoost / LightGBM / CatBoost / all")
    parser.add_argument("--dates", nargs="+", default=None, help="指定日期 YYYY-MM-DD")
    args = parser.parse_args()

    targets = ["XGBoost", "LightGBM", "CatBoost"] if args.model == "all" else [args.model]
    for t in targets:
        run_one(t, specific_dates=args.dates)
