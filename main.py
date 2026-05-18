"""
飯店營收預測主程式
執行方式：python main.py
"""
import sys
import io
import warnings
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta

# Force UTF-8 stdout so Chinese characters display correctly on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

from src.config import (
    DATA_PATH, FIGURES_DIR, MODELS_DIR, RESULTS_DIR,
    DATA_END, N_TRIALS, CATEGORICAL_FEATURES,
)
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features, encode_for_xgboost,
    encode_for_lgbm, encode_for_catboost, get_feature_columns,
)
from src.models.xgboost_model import XGBoostModel
from src.models.lgbm_model import LGBMModel
from src.models.catboost_model import CatBoostModel
from src.tuner import tune_model
from src.evaluator import evaluate, build_comparison_table
from src.visualizer import (
    plot_training_timeseries, plot_insample,
    plot_transition, plot_testing_only, plot_residuals,
)
from src.interpretability import run_shap_analysis

# 確保輸出資料夾存在
for d in [FIGURES_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def split_data(df: pd.DataFrame):
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df = df.loc[test_start:]
    print(f"Train: {train_df.index.min().date()} ~ {train_df.index.max().date()}  ({len(train_df)} days)")
    print(f"Test : {test_df.index.min().date()} ~ {test_df.index.max().date()}  ({len(test_df)} days)")
    return train_df, test_df


def run_model(model_class, model_name: str, X_train, y_train, X_test, y_test,
              train_df, test_df):
    print(f"\n{'='*60}")
    print(f"訓練中：{model_name}")
    print('='*60)

    best_params, study, tune_time = tune_model(
        model_class, model_name, X_train, y_train, n_trials=N_TRIALS
    )
    print(f"  Optuna 完成，最佳 CV RMSE: {study.best_value:,.0f}，耗時: {tune_time:.1f}s")
    print(f"  最佳參數: {best_params}")

    model = model_class(params=best_params)
    model.fit(X_train, y_train)
    model.save(MODELS_DIR / f"{model_name}_best.pkl")

    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_metrics = evaluate(y_train, train_preds)
    test_metrics = evaluate(y_test, test_preds)

    print(f"\n  [Train] MAE={train_metrics['MAE']:,.0f}  RMSE={train_metrics['RMSE']:,.0f}"
          f"  SMAPE={train_metrics['SMAPE']:.2f}%  R2={train_metrics['R2']:.4f}")
    print(f"  [Test ] MAE={test_metrics['MAE']:,.0f}  RMSE={test_metrics['RMSE']:,.0f}"
          f"  SMAPE={test_metrics['SMAPE']:.2f}%  R2={test_metrics['R2']:.4f}")

    # 繪圖（timeseries 由 main 統一呼叫一次，此處只畫模型專屬圖）
    plot_insample(train_df, train_preds, FIGURES_DIR, model_name)
    plot_transition(train_df, train_preds, test_df, test_preds, FIGURES_DIR, model_name)
    plot_testing_only(test_df, test_preds, test_metrics["SMAPE"], FIGURES_DIR, model_name)
    plot_residuals(test_df, test_preds, FIGURES_DIR, model_name)
    print(f"  圖片已儲存至 {FIGURES_DIR}")

    return model, test_metrics, tune_time


def main():
    print("=" * 60)
    print("飯店營收預測專案")
    print("=" * 60)

    # 1. 載入資料
    print("\n[1/6] 載入資料...")
    raw_df = load_and_prepare()
    df_fe = add_temporal_features(raw_df)
    print(f"  資料範圍: {df_fe.index.min().date()} ~ {df_fe.index.max().date()}  ({len(df_fe)} days)")
    print(f"  特徵欄位: {get_feature_columns(df_fe)}")
    print(f"  Zero-Revenue days: {(df_fe['Revenue'] == 0).sum()}")

    # 2. Train / Test 切分
    print("\n[2/6] 切分 Train / Test...")
    train_df, test_df = split_data(df_fe)

    # 3. 時序總覽圖（共用，只畫一次）
    plot_training_timeseries(train_df, test_df, FIGURES_DIR)
    print(f"  Timeseries 圖已儲存至 {FIGURES_DIR / 'timeseries.png'}")

    # 4. 各模型訓練
    print("\n[3/6] 開始訓練三個模型...")
    results = {}

    # --- XGBoost ---
    X_tr_xgb, enc = encode_for_xgboost(train_df.drop(columns=["Revenue"]), fit=True)
    X_te_xgb, _ = encode_for_xgboost(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)
    y_train = train_df["Revenue"]
    y_test = test_df["Revenue"]

    model_xgb, xgb_metrics, xgb_time = run_model(
        XGBoostModel, "XGBoost", X_tr_xgb, y_train, X_te_xgb, y_test, train_df, test_df
    )
    results["XGBoost"] = {"metrics": xgb_metrics, "training_time": xgb_time, "n_trials": N_TRIALS}

    # --- LightGBM ---
    X_tr_lgb, lgb_encoders = encode_for_lgbm(train_df.drop(columns=["Revenue"]), fit=True)
    X_te_lgb, _ = encode_for_lgbm(test_df.drop(columns=["Revenue"]), label_encoders=lgb_encoders, fit=False)

    model_lgb, lgb_metrics, lgb_time = run_model(
        LGBMModel, "LightGBM", X_tr_lgb, y_train, X_te_lgb, y_test, train_df, test_df
    )
    results["LightGBM"] = {"metrics": lgb_metrics, "training_time": lgb_time, "n_trials": N_TRIALS}

    # --- CatBoost ---
    X_tr_cat = encode_for_catboost(train_df.drop(columns=["Revenue"]))
    X_te_cat = encode_for_catboost(test_df.drop(columns=["Revenue"]))

    model_cat, cat_metrics, cat_time = run_model(
        CatBoostModel, "CatBoost", X_tr_cat, y_train, X_te_cat, y_test, train_df, test_df
    )
    results["CatBoost"] = {"metrics": cat_metrics, "training_time": cat_time, "n_trials": N_TRIALS}

    # 4. 比較表格
    print("\n[4/6] 生成比較表格...")
    comparison = build_comparison_table(results, RESULTS_DIR)

    # 5. SHAP 解釋性分析
    print("\n[5/6] SHAP 解釋性分析（三個模型）...")
    run_shap_analysis(model_xgb, "XGBoost", X_tr_xgb, X_te_xgb, y_train, y_test, FIGURES_DIR, RESULTS_DIR)
    run_shap_analysis(model_lgb, "LightGBM", X_tr_lgb, X_te_lgb, y_train, y_test, FIGURES_DIR, RESULTS_DIR)
    run_shap_analysis(model_cat, "CatBoost", X_tr_cat, X_te_cat, y_train, y_test, FIGURES_DIR, RESULTS_DIR)

    # 6. 完成
    print("\n[6/6] 全部完成！")
    print(f"  圖片  → {FIGURES_DIR}")
    print(f"  模型  → {MODELS_DIR}")
    print(f"  結果  → {RESULTS_DIR}")
    print("\n最終比較表：")
    print(comparison.to_string())


if __name__ == "__main__":
    main()
