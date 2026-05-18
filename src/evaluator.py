import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    # 分母為 0 的情況（真實值和預測值都是 0）視為誤差 0
    ratio = np.where(denominator == 0, 0, np.abs(y_true - y_pred) / denominator)
    return float(np.mean(ratio) * 100)


def evaluate(y_true, y_pred) -> dict:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    zero_days = int(np.sum(y_true == 0))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "SMAPE": smape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "Zero_Days": zero_days,
    }


def build_comparison_table(results: dict, results_dir) -> pd.DataFrame:
    rows = []
    for model_name, info in results.items():
        row = {"Model": model_name}
        row.update(info["metrics"])
        row["Training_Time_s"] = round(info["training_time"], 2)
        row["Optuna_Trials"] = info["n_trials"]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    df.to_csv(results_dir / "comparison_table.csv")
    print(f"\n{'='*60}")
    print("Model Comparison Table")
    print('='*60)
    print(df.to_string())
    return df
