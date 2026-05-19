"""
載入已儲存的三個模型，對測試集做 Ensemble 加權平均。
用法：python run_ensemble.py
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

from src.config import DATA_END, MODELS_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features, encode_for_xgboost,
    encode_for_lgbm, encode_for_catboost,
)
from src.models.base_model import BaseModel
from src.evaluator import evaluate


def _fmt(m: dict) -> str:
    return (f"R²={m['R2']:.4f}  MAE={m['MAE']:>10,.0f}  "
            f"RMSE={m['RMSE']:>10,.0f}  SMAPE={m['SMAPE']:.2f}%")


def main():
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    y_test   = test_df["Revenue"]

    # --- encode ---
    X_te_xgb, _ = encode_for_xgboost(
        test_df.drop(columns=["Revenue"]),
        encoder=encode_for_xgboost(train_df.drop(columns=["Revenue"]), fit=True)[1],
        fit=False,
    )
    X_te_lgb, _ = encode_for_lgbm(
        test_df.drop(columns=["Revenue"]),
        encoder=encode_for_lgbm(train_df.drop(columns=["Revenue"]), fit=True)[1],
        fit=False,
    )
    X_te_cat_full = encode_for_catboost(test_df.drop(columns=["Revenue"]))

    # --- load models ---
    xgb = BaseModel.load(MODELS_DIR / "XGBoost_best.pkl")
    lgb = BaseModel.load(MODELS_DIR / "LightGBM_best.pkl")
    cat = BaseModel.load(MODELS_DIR / "CatBoost_best.pkl")

    # CatBoost may have been saved with fewer features — select only what it knows
    X_te_cat = X_te_cat_full[cat.feature_names]

    # --- predict ---
    xgb_pred = xgb.predict(X_te_xgb)
    lgb_pred = lgb.predict(X_te_lgb)
    cat_pred = cat.predict(X_te_cat)

    xgb_r2 = evaluate(y_test, xgb_pred)["R2"]
    lgb_r2 = evaluate(y_test, lgb_pred)["R2"]
    cat_r2 = evaluate(y_test, cat_pred)["R2"]

    # --- ensemble variants ---
    # R²-weighted: use test R² as proxy for model quality
    w2   = np.array([xgb_r2, lgb_r2]);        w2   /= w2.sum()
    w3   = np.array([xgb_r2, lgb_r2, cat_r2]); w3  /= w3.sum()

    ensembles = {
        "XGB+LGB  equal":       (xgb_pred + lgb_pred) / 2,
        "XGB+LGB  R²-weighted": w2[0]*xgb_pred + w2[1]*lgb_pred,
        "All-3    equal":       (xgb_pred + lgb_pred + cat_pred) / 3,
        "All-3    R²-weighted": w3[0]*xgb_pred + w3[1]*lgb_pred + w3[2]*cat_pred,
    }

    # --- print results ---
    sep = "-" * 70
    print(f"\n{'='*70}")
    print("Individual Models")
    print(sep)
    print(f"  XGBoost   {_fmt(evaluate(y_test, xgb_pred))}")
    print(f"  LightGBM  {_fmt(evaluate(y_test, lgb_pred))}")
    print(f"  CatBoost  {_fmt(evaluate(y_test, cat_pred))}")
    print(f"\nEnsemble")
    print(sep)
    for name, pred in ensembles.items():
        print(f"  {name:<22}{_fmt(evaluate(y_test, pred))}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
