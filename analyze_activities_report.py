"""
analyze_activities_report.py
按 activity_selection_report.md 的方式分析各活動顯著性
資料來源：主 Excel 的 ActivityName 欄（與模型 IsActivity 特徵一致）

方法一：Mann-Whitney U（XGBoost 殘差，同月份分層）
方法二：Revenue OLS（Month + IsHoliday + WeekdayTag + VocationTag + 活動指標）

執行：
    python analyze_activities_report.py
"""
import sys, io, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from pathlib import Path
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.data_loader import load_raw_data, load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.config import DATA_END, TRAIN_START, FEATURE_COLS, MODELS_DIR
from src.models.base_model import BaseModel

# ── 資料準備 ────────────────────────────────────────────────────────────────
print("載入資料與模型...")
raw = load_raw_data()
activity_name_raw = raw["ActivityName"] if "ActivityName" in raw.columns else pd.Series(dtype=object)

df_base = load_and_prepare()
df_feat  = add_temporal_features(df_base)
feat_cols = [c for c in FEATURE_COLS if c in df_feat.columns]

test_start  = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_start = pd.Timestamp(TRAIN_START)

train_df = df_feat.loc[train_start : test_start - pd.Timedelta(days=1)]
test_df  = df_feat.loc[test_start:]

X_tr, enc = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te, _   = encode_for_xgboost(test_df[feat_cols], encoder=enc, fit=False)

model = BaseModel.load(MODELS_DIR / "XGBoost_best.pkl")

df_all = pd.concat([
    pd.DataFrame({"Revenue": train_df["Revenue"], "pred": model.predict(X_tr)}, index=train_df.index),
    pd.DataFrame({"Revenue": test_df["Revenue"],  "pred": model.predict(X_te)}, index=test_df.index),
])
df_all["residual"]     = df_all["Revenue"] - df_all["pred"]
df_all["month"]        = df_all.index.month
df_all["ActivityName"] = activity_name_raw.reindex(df_all.index)

# 訓練期子集（用於計算訓練 n）
train_mask = df_all.index < test_start

# ── 活動清單：總 n ≥ 5（顯示用）；訓練期 n ≥ 5（推薦加入 feature 用）──────
all_acts = df_all["ActivityName"].dropna().unique()
train_n_map = {
    act: int((df_all.loc[train_mask, "ActivityName"] == act).sum())
    for act in all_acts
}
total_n_map = {
    act: int((df_all["ActivityName"] == act).sum())
    for act in all_acts
}
acts_to_analyze = [a for a in all_acts if total_n_map[a] >= 5]

print(f"總 n ≥ 5 的活動共 {len(acts_to_analyze)} 個（總活動 {len(all_acts)} 個）")
print(f"其中訓練期 n ≥ 5 的活動共 {sum(1 for a in acts_to_analyze if train_n_map[a] >= 5)} 個\n")

# ── 方法一：Mann-Whitney U（殘差，同月份分層）──────────────────────────────
resid_results = {}
for act in acts_to_analyze:
    act_mask   = df_all["ActivityName"] == act
    act_days   = df_all[act_mask]
    act_months = set(act_days.index.month)
    ctrl       = df_all[df_all.index.month.isin(act_months) & ~act_mask]
    if len(ctrl) < 5:
        ctrl = df_all[~act_mask]
    _, pval = stats.mannwhitneyu(act_days["residual"].values, ctrl["residual"].values, alternative="two-sided")
    resid_results[act] = {
        "resid_diff": float(act_days["residual"].mean() - ctrl["residual"].mean()),
        "resid_p":    pval,
    }

# ── 方法二：Revenue OLS ──────────────────────────────────────────────────────
ctrl_df = df_feat.loc[df_all.index, ["IsHoliday", "VocationTag", "WeekdayTag", "Month"]].copy()
for col in ["WeekdayTag", "Month"]:
    ctrl_df[col] = ctrl_df[col].astype(object)
ctrl_dummies = pd.get_dummies(ctrl_df[["WeekdayTag", "Month"]], drop_first=True, dtype=float)

iso = ctrl_df["IsHoliday"].astype(float)
voc = ctrl_df["VocationTag"]
voc = voc.cat.codes.astype(float) if hasattr(voc, "cat") else voc.astype(float)

act_col_map = {}
df_act_X = pd.DataFrame(index=df_all.index)
for i, act in enumerate(acts_to_analyze):
    col = f"a{i:03d}"
    df_act_X[col] = (df_all["ActivityName"] == act).astype(float)
    act_col_map[col] = act

X_rev = pd.concat([
    pd.DataFrame({"IsHoliday": iso, "VocationTag": voc}, index=df_all.index),
    ctrl_dummies, df_act_X,
], axis=1).astype(float)
X_rev = sm.add_constant(X_rev)
rev_res = sm.OLS(df_all["Revenue"].astype(float), X_rev).fit(cov_type="HC3")

ols_results = {}
for col, act in act_col_map.items():
    ols_results[act] = {
        "ols_coef": rev_res.params[col],
        "ols_p":    rev_res.pvalues[col],
    }

# ── 彙整結果表 ───────────────────────────────────────────────────────────────
rows = []
for act in acts_to_analyze:
    r = resid_results[act]
    o = ols_results[act]
    train_n = train_n_map[act]
    resid_sig = ("**" if r["resid_p"] < 0.01 else
                 ("*"  if r["resid_p"] < 0.05 else
                  ("." if r["resid_p"] < 0.10 else "")))
    ols_sig   = ("**" if o["ols_p"] < 0.01 else
                 ("*"  if o["ols_p"] < 0.05 else
                  ("." if o["ols_p"] < 0.10 else "")))
    consistent = (r["resid_diff"] > 0) == (o["ols_coef"] > 0)
    both_sig   = bool(resid_sig in ("**", "*") and ols_sig in ("**", "*"))
    rows.append({
        "ActivityName": act,
        "train_n":      train_n,
        "total_n":      total_n_map[act],
        "resid_diff":   r["resid_diff"],
        "resid_sig":    resid_sig,
        "resid_p":      r["resid_p"],
        "ols_coef":     o["ols_coef"],
        "ols_sig":      ols_sig,
        "ols_p":        o["ols_p"],
        "consistent":   consistent,
        "both_sig":     both_sig,
    })

summary = pd.DataFrame(rows).sort_values("ols_coef", ascending=False).reset_index(drop=True)

# ── 輸出 ─────────────────────────────────────────────────────────────────────
header = f"{'活動名稱':<32} {'訓n':>4} {'總n':>4} {'殘差差值':>10} {'R顯著':>5} {'OLS係數':>10} {'O顯著':>5} {'一致':>5}"
sep    = "-" * 80

print("=" * 80)
print("【正效益活動】（OLS係數 > 0）")
print(header)
print(sep)
pos = summary[summary["ols_coef"] > 0]
for _, r in pos.iterrows():
    consist = "✓✓" if r["both_sig"] else ("✓" if r["consistent"] else "✗")
    flag = "⚠訓n<5" if r["train_n"] < 5 else ""
    print(f"{r['ActivityName']:<32} {r['train_n']:>4} {r['total_n']:>4} "
          f"{r['resid_diff']:>+10,.0f} {r['resid_sig']:>5} "
          f"{r['ols_coef']:>+10,.0f} {r['ols_sig']:>5} {consist:>5}  {flag}")

print()
print("【負效益活動】（OLS係數 < 0）")
print(header)
print(sep)
neg = summary[summary["ols_coef"] < 0]
for _, r in neg.iterrows():
    consist = "✓✓" if r["both_sig"] else ("✓" if r["consistent"] else "✗")
    flag = "⚠訓n<5" if r["train_n"] < 5 else ""
    print(f"{r['ActivityName']:<32} {r['train_n']:>4} {r['total_n']:>4} "
          f"{r['resid_diff']:>+10,.0f} {r['resid_sig']:>5} "
          f"{r['ols_coef']:>+10,.0f} {r['ols_sig']:>5} {consist:>5}  {flag}")

print("=" * 80)
print(f"Revenue OLS R² = {rev_res.rsquared:.4f}")
print()

# ── 建議候選清單 ────────────────────────────────────────────────────────────
print("【建議加入 _POSITIVE_ACTIVITIES（訓練n≥5 + OLS顯著正效益）】")
candidates = summary[
    (summary["ols_coef"] > 0) &
    (summary["train_n"] >= 5) &
    (summary["ols_sig"].isin(["**", "*", "."]))
].copy()
for _, r in candidates.iterrows():
    priority = "A" if r["both_sig"] else ("B" if r["ols_sig"] in ("**", "*") else "C")
    print(f"  {priority}  {r['ActivityName']}  (訓練n={r['train_n']}, OLS={r['ols_coef']:+,.0f}{r['ols_sig']}, 殘差={r['resid_diff']:+,.0f}{r['resid_sig']})")

print()
print("【參考：訓練n<5，統計力不足，暫不推薦加入 feature】")
insuf = summary[
    (summary["ols_coef"] > 0) &
    (summary["train_n"] < 5) &
    (summary["ols_sig"].isin(["**", "*", "."]))
].copy()
for _, r in insuf.iterrows():
    print(f"  ·  {r['ActivityName']}  (訓練n={r['train_n']}/總n={r['total_n']}, OLS={r['ols_coef']:+,.0f}{r['ols_sig']})")

print("\n完成！")
