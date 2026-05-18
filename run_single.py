"""
單獨重訓某個模型並更新比較表格。
用法：python run_single.py LightGBM
"""
import sys
import io
import warnings
import pandas as pd
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, N_TRIALS, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import (
    add_temporal_features, encode_for_xgboost,
    encode_for_lgbm, encode_for_catboost,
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

MODEL_MAP = {
    "XGBoost": (XGBoostModel, encode_for_xgboost),
    "LightGBM": (LGBMModel, encode_for_lgbm),
    "CatBoost": (CatBoostModel, encode_for_catboost),
}

for d in [FIGURES_DIR, MODELS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def main(target_model: str):
    assert target_model in MODEL_MAP, f"Unknown model: {target_model}"
    model_class, encode_fn = MODEL_MAP[target_model]

    # 載入資料
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df = df.loc[test_start:]
    y_train = train_df["Revenue"]
    y_test = test_df["Revenue"]

    # 編碼
    if target_model == "XGBoost":
        X_tr, enc = encode_fn(train_df.drop(columns=["Revenue"]), fit=True)
        X_te, _ = encode_fn(test_df.drop(columns=["Revenue"]), encoder=enc, fit=False)
    elif target_model == "LightGBM":
        X_tr, les = encode_fn(train_df.drop(columns=["Revenue"]), fit=True)
        X_te, _ = encode_fn(test_df.drop(columns=["Revenue"]), label_encoders=les, fit=False)
    else:  # CatBoost
        X_tr = encode_fn(train_df.drop(columns=["Revenue"]))
        X_te = encode_fn(test_df.drop(columns=["Revenue"]))

    # 調參 + 訓練
    print(f"\n{'='*60}\n訓練：{target_model}\n{'='*60}")
    best_params, study, tune_time = tune_model(
        model_class, target_model, X_tr, y_train, n_trials=N_TRIALS
    )
    print(f"Optuna 完成，最佳 CV RMSE: {study.best_value:,.0f}，耗時: {tune_time:.1f}s")
    print(f"最佳參數: {best_params}")

    model = model_class(params=best_params)
    model.fit(X_tr, y_train)
    model.save(MODELS_DIR / f"{target_model}_best.pkl")

    train_preds = model.predict(X_tr)
    test_preds = model.predict(X_te)
    train_metrics = evaluate(y_train, train_preds)
    test_metrics = evaluate(y_test, test_preds)

    print(f"\n[Train] MAE={train_metrics['MAE']:,.0f}  RMSE={train_metrics['RMSE']:,.0f}"
          f"  SMAPE={train_metrics['SMAPE']:.2f}%  R2={train_metrics['R2']:.4f}")
    print(f"[Test ] MAE={test_metrics['MAE']:,.0f}  RMSE={test_metrics['RMSE']:,.0f}"
          f"  SMAPE={test_metrics['SMAPE']:.2f}%  R2={test_metrics['R2']:.4f}")

    # 繪圖（timeseries 共用，重新產生一次；模型圖存入子資料夾）
    plot_training_timeseries(train_df, test_df, FIGURES_DIR)
    plot_insample(train_df, train_preds, FIGURES_DIR, target_model)
    plot_transition(train_df, train_preds, test_df, test_preds, FIGURES_DIR, target_model)
    plot_testing_only(test_df, test_preds, test_metrics["SMAPE"], FIGURES_DIR, target_model)
    plot_residuals(test_df, test_preds, FIGURES_DIR, target_model)

    # SHAP
    run_shap_analysis(model, target_model, X_tr, X_te, y_train, y_test, FIGURES_DIR, RESULTS_DIR)

    # 更新比較表格
    csv_path = RESULTS_DIR / "comparison_table.csv"
    if csv_path.exists():
        existing = pd.read_csv(csv_path, index_col="Model")
        existing.loc[target_model] = {
            "MAE": test_metrics["MAE"],
            "RMSE": test_metrics["RMSE"],
            "SMAPE": test_metrics["SMAPE"],
            "R2": test_metrics["R2"],
            "Zero_Days": test_metrics["Zero_Days"],
            "Training_Time_s": round(tune_time, 2),
            "Optuna_Trials": N_TRIALS,
        }
        existing.to_csv(csv_path)
        print(f"\n比較表格已更新：\n{existing.to_string()}")
    else:
        results = {target_model: {"metrics": test_metrics, "training_time": tune_time, "n_trials": N_TRIALS}}
        build_comparison_table(results, RESULTS_DIR)

    print(f"\n完成！圖片 -> {FIGURES_DIR}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "LightGBM"
    main(target)
