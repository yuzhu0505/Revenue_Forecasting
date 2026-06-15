"""
IsActivity 16 種排列組合消融實驗
固定：澎湖縣演藝廳春節公演, 澎湖國際海上花火節, 澎湖國際鐵人三項賽
變數：七美星空(✓/✗) × 春之賞鷗季(✓/✗) × 夏之石滬季(✓/✗) × 菊島馬拉松(✓/✗)
"""
import sys, io, warnings, itertools
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from dateutil.relativedelta import relativedelta
from src.config import DATA_END, N_TRIALS, RANDOM_STATE, RESULTS_DIR, FEATURE_COLS
from src.data_loader import load_and_prepare
import src.feature_engineering as fe
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.models.xgboost_model import XGBoostModel
from src.tuner import tune_model
from src.evaluator import evaluate

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE      = {"澎湖縣演藝廳春節公演", "澎湖國際海上花火節", "澎湖國際鐵人三項賽"}
OPTIONAL  = ["七美星空音樂晚會", "春之賞鷗季", "夏之石滬季（吉貝）"]
MARATHON  = "菊島澎湖跨海馬拉松"

SHORT = {
    "七美星空音樂晚會":  "七美星空",
    "春之賞鷗季":       "賞鷗季",
    "夏之石滬季（吉貝）": "石滬季",
}

raw_df     = load_and_prepare()
test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)

records    = []
total      = 2 ** 4  # 16

print(f"開始 {total} 種組合實驗（每組 {N_TRIALS} 次 Optuna）\n{'='*70}")

combo_num = 0
for keep_flags in itertools.product([True, False], repeat=3):   # 保留/移除 OPTIONAL 三個
    for add_m in [False, True]:
        combo_num += 1

        acts   = BASE.copy()
        kept   = []
        removed = []
        for keep, name in zip(keep_flags, OPTIONAL):
            if keep:
                acts.add(name)
                kept.append(SHORT[name])
            else:
                removed.append(SHORT[name])
        if add_m:
            acts.add(MARATHON)

        # --- 組合說明 ---
        parts = []
        if removed:
            parts.append("移除:" + "+".join(removed))
        if add_m:
            parts.append("+馬拉松")
        label = "基準(6活動)" if not parts else "  ".join(parts)

        print(f"[{combo_num:02d}/{total}] {label}  (共 {len(acts)} 個活動)")

        # --- monkey-patch 模組層級變數 ---
        fe._POSITIVE_ACTIVITIES = acts

        # --- feature engineering ---
        df       = add_temporal_features(raw_df)
        train_df = df.loc[:test_start - pd.Timedelta(days=1)]
        test_df  = df.loc[test_start:]
        y_train  = train_df["Revenue"]
        y_test   = test_df["Revenue"]

        feat_cols      = [c for c in FEATURE_COLS if c in train_df.columns]
        X_tr, enc      = encode_for_xgboost(train_df[feat_cols], fit=True)
        X_te, _        = encode_for_xgboost(test_df[feat_cols], encoder=enc, fit=False)

        # --- Optuna + 訓練 ---
        best_params, study, tune_time = tune_model(
            XGBoostModel, "XGBoost", X_tr, y_train,
            n_trials=N_TRIALS, seed=RANDOM_STATE,
        )
        model = XGBoostModel(params=best_params)
        model.fit(X_tr, y_train)

        metrics = evaluate(y_test, model.predict(X_te))
        smape   = metrics["SMAPE"]
        r2      = metrics["R2"]

        print(f"        → SMAPE={smape:.2f}%  R²={r2:.4f}  耗時={tune_time:.0f}s\n")

        records.append({
            "排名":       None,
            "組合說明":   label,
            "活動數":     len(acts),
            "七美星空":   "✓" if "七美星空音樂晚會"  in acts else "✗",
            "賞鷗季":     "✓" if "春之賞鷗季"        in acts else "✗",
            "石滬季":     "✓" if "夏之石滬季（吉貝）" in acts else "✗",
            "菊島馬拉松": "✓" if MARATHON             in acts else "✗",
            "SMAPE(%)":  round(smape, 2),
            "R2":         round(r2, 4),
        })

# --- 輸出結果 ---
result_df = pd.DataFrame(records).sort_values("SMAPE(%)").reset_index(drop=True)
result_df["排名"] = result_df.index + 1

out_path = RESULTS_DIR / "ablation_results.csv"
result_df.to_csv(out_path, index=False, encoding="utf-8-sig")

print("\n" + "="*70)
print("【最終排名】按 SMAPE 由低到高")
print("="*70)
print(result_df.to_string(index=False))
print(f"\n結果已存至 {out_path}")
