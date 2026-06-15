"""
analyze_activities_csv.py
用 activity_by_year CSV 的完整日期範圍重跑活動效益分析。
- 重訓 XGBoost（不含 IsActivity，17 特徵），取全資料殘差
- 殘差 Mann-Whitney U（同月份分層）
- Revenue OLS（Month + IsHoliday + WeekdayTag + VocationTag + 各活動指標）

執行：
    $env:PYTHONIOENCODING="utf-8"; python analyze_activities_csv.py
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

from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features, encode_for_xgboost
from src.config import DATA_END, TRAIN_START, FEATURE_COLS, N_TRIALS, RANDOM_STATE
from src.models.xgboost_model import XGBoostModel
from src.tuner import tune_model

# 活動日曆資料（來源：activity_by_year - activity_by_year.pdf）
_ACTIVITY_DATA = [
    ("澎湖國際海上花火節","2022/4/25","2022/6/30",4),
    ("七美星空音樂晚會","2022/5/29","2022/5/30",2),
    ("七美星空音樂晚會","2022/6/28","2022/6/29",2),
    ("七美星空音樂晚會","2022/7/27","2022/7/28",2),
    ("七美星空音樂晚會","2022/8/27","2022/8/28",2),
    ("菊島澎湖跨海馬拉松","2022/11/6","2022/11/6",3),
    ("澎湖縣演藝廳春節公演","2023/1/22","2023/1/23",2),
    ("澎湖縣演藝廳春節公演","2023/1/24","2023/1/25",2),
    ("元宵乞龜活動","2023/2/4","2023/2/7",2),
    ("全國學生美術比賽優勝作品巡迴展","2023/2/18","2023/3/5",1),
    ("澎湖訪古季","2023/2/25","2023/3/26",2),
    ("澎湖自行車領騎服務","2023/3/1","2023/6/30",1),
    ("咾咕石創作展","2023/3/4","2023/3/26",1),
    ("馬公國中、中正國小美術班教學成果聯展","2023/3/17","2023/4/9",1),
    ("文化局研習班成果展","2023/3/25","2023/4/23",1),
    ("國立馬公高中111學年度墨齋書法社社員展","2023/4/1","2023/4/23",1),
    ("小農市集","2023/4/1","2023/4/1",1),
    ("國立馬公高級中學111學年度美術班第29屆畢業美展","2023/4/15","2023/5/7",1),
    ("澎湖國際海上花火節煙火試放","2023/4/13","2023/4/13",4),
    ("澎湖國際海上花火節","2023/4/20","2023/6/29",4),
    ("藝術深耕-靜態成果展","2023/5/5","2023/5/26",1),
    ("七美星空音樂晚會","2023/5/5","2023/5/5",2),
    ("七美星空音樂晚會","2023/6/10","2023/6/10",2),
    ("七美星空音樂晚會","2023/7/14","2023/7/14",2),
    ("七美星空音樂晚會","2023/8/12","2023/8/12",2),
    ("春之賞鷗季","2023/5/19","2023/7/7",2),
    ("海洋國家公園攝影展","2023/6/8","2023/7/8",1),
    ("澎湖夏日花火大會","2023/6/10","2023/7/1",1),
    ("泳渡澎湖灣","2023/6/18","2023/6/18",3),
    ("澎湖龍舟競賽","2023/6/22","2023/6/22",3),
    ("夏之石滬季（吉貝）","2023/6/30","2023/9/3",2),
    ("澎湖嶋意象πⅡ","2023/7/8","2023/7/30",1),
    ("高雄現代畫展","2023/7/13","2023/7/23",1),
    ("澎湖黃金海岸音樂嘉年華活動","2023/7/14","2023/7/15",2),
    ("石友會","2023/7/25","2023/8/2",1),
    ("童玩節","2023/7/29","2023/7/30",2),
    ("澎湖國際燈光藝術節","2023/9/21","2023/11/26",1),
    ("全國帆船錦標賽","2023/8/3","2023/8/6",3),
    ("菊島鄉詩(西瀛畫會)","2023/8/5","2023/8/27",1),
    ("無紙境-呂嘉萍國際紙藝術策展","2023/8/9","2023/9/30",1),
    ("菊島盃全國青少年棒球錦標賽","2023/8/9","2023/8/13",3),
    ("菊島盃(全)國(際)少年棒球錦標賽","2023/8/15","2023/8/20",3),
    ("澎湖追風音樂燈光節","2023/8/19","2023/9/30",4),
    ("菊島盃全國慢速壘球邀請賽","2023/8/26","2023/8/27",3),
    ("年菊島觀光盃冬季球類錦標賽","2023/9/1","2023/10/31",1),
    ("美術家聯展","2023/9/3","2023/10/3",1),
    ("澎湖林投牽罟趣","2023/9/15","2023/10/27",2),
    ("澎湖跳島101K自行車","2023/9/17","2023/9/17",3),
    ("澎湖奇岩季","2023/9/30","2023/11/18",2),
    ("戀戀海味澎湖美食假期","2023/10/1","2023/12/31",1),
    ("澎湖縣青溪新文藝學會112年會員聯展","2023/10/7","2023/10/29",1),
    ("澎湖成功撸魚栽樂","2023/10/7","2023/11/11",2),
    ("澎湖縣樹石盆景研究協會112年第20屆第一次會員聯展","2023/10/13","2023/10/17",1),
    ("澎湖縣長青學苑作品聯展","2023/10/21","2023/11/12",1),
    ("澎湖冬季風浪板公開賽","2023/11/1","2023/11/30",1),
    ("游淑貞的平面視覺設計創作個展","2023/11/4","2023/11/26",1),
    ("菊島澎湖跨海馬拉松","2023/11/5","2023/11/5",3),
    ("澎湖縣書法學會會員作品展","2023/11/18","2023/12/10",1),
    ("水漾鄉情-莊浩志、陳冠豪聯展","2023/12/2","2023/12/24",1),
    ("澎湖縣攝影協會112年慶祝創會49周年攝影聯展","2023/12/16","2023/12/31",1),
    ("聖誕活動","2023/12/24","2023/12/24",2),
    ("「潮樂採味-澎湖紫菜海田文化體驗」活動","2024/1/3","2024/2/29",1),
    ("澎湖縣演藝廳春節公演","2024/2/11","2024/2/12",2),
    ("澎湖訪古季","2024/2/23","2024/3/31",2),
    ("澎湖自行車領騎服務","2024/3/1","2024/6/30",1),
    ("澎湖美術館月","2024/3/16","2024/4/21",1),
    ("菊島澎湖跨馬拉松-望安場嘉年華活動","2024/3/31","2024/3/31",3),
    ("澎湖國際海上花火節煙火試放","2024/4/18","2024/4/18",4),
    ("澎湖國際海上花火節煙火試放","2024/4/25","2024/4/25",4),
    ("澎湖國際海上花火節","2024/5/2","2024/7/30",4),
    ("澎湖國際鐵人三項賽","2024/5/18","2024/5/19",3),
    ("澎湖博物館月","2024/5/4","2024/6/2",1),
    ("春之賞鷗季","2024/5/17","2024/7/5",2),
    ("澎湖吸館-音樂市集活動","2024/6/1","2024/6/2",2),
    ("七美星空音樂晚會","2024/6/1","2024/6/1",2),
    ("澎湖龍舟競賽","2024/6/10","2024/6/10",3),
    ("夏之石滬季（吉貝）","2024/6/15","2024/9/7",2),
    ("泳渡澎湖灣","2024/6/30","2024/6/30",3),
    ("童玩節","2024/7/13","2024/7/14",2),
    ("菊島盃全國青少年棒球錦標賽","2024/8/8","2024/8/13",3),
    ("菊島盃(全)國(際)少年棒球錦標賽","2024/8/15","2024/8/20",3),
    ("全國帆船錦標賽","2024/8/15","2024/8/18",3),
    ("菊島盃全國慢速壘球邀請賽","2024/8/24","2024/8/25",3),
    ("澎湖追風音樂燈光節","2024/8/30","2024/11/3",4),
    ("年菊島觀光盃冬季球類錦標賽","2024/9/1","2024/10/31",1),
    ("澎湖奇岩季","2024/9/21","2024/11/9",2),
    ("澎湖跳島101K自行車","2024/9/22","2024/9/22",3),
    ("澎湖鹹水煙藝術季","2024/10/12","2024/10/26",2),
    ("年澎湖冬季風浪板公開賽","2024/11/1","2024/11/30",1),
    ("菊島澎湖跨海馬拉松","2024/11/3","2024/11/3",3),
    ("澎湖大行軍","2024/12/28","2024/12/28",2),
    ("元宵乞龜活動","2025/2/12","2025/2/14",2),
    ("澎湖國際鐵人三項賽","2025/4/13","2025/4/13",3),
    ("澎湖國際海上花火節煙火試放","2025/4/28","2025/4/28",4),
    ("澎湖國際海上花火節","2025/5/5","2025/7/29",4),
    ("澎湖國際沙灘狂想曲","2025/8/8","2025/8/9",4),
    ("澎湖國際沙灘狂想曲","2025/8/15","2025/8/16",4),
    ("澎湖國際沙灘狂想曲","2025/8/23","2025/8/23",4),
    ("澎湖追風音樂燈光節","2025/8/29","2025/11/2",4),
    ("澎湖跳島101K自行車","2025/9/20","2025/9/20",3),
    ("菊島澎湖跨海馬拉松","2025/11/2","2025/11/2",3),
    ("篤行文化音樂漫時光","2025/11/8","2025/11/9",1),
    ("澎湖大行軍","2025/11/29","2025/11/29",2),
    ("澎湖大行軍","2025/12/13","2025/12/13",2),
    ("年年有魚主題路跑","2026/1/18","2026/1/18",3),
    ("全國小學籃球冬季聯賽","2026/1/19","2026/1/23",3),
    ("澎湖縣演藝廳春節公演","2026/2/17","2026/2/18",2),
    ("春季/秋季領騎服務","2026/3/1","2026/6/30",1),
    ("元宵乞龜活動","2026/3/3","2026/3/5",2),
    ("澎湖美術館月","2026/3/7","2026/4/26",1),
    ("全國中小學師生手球錦標賽","2026/3/12","2026/3/19",3),
    ("全國自由盃桌球錦標賽","2026/3/21","2026/3/22",3),
    ("春時、村食，澎湖旅讀節","2026/4/4","2026/4/5",2),
    ("澎湖國際鐵人三項賽","2026/4/11","2026/4/12",3),
    ("澎湖國際海上花火節煙火試放","2026/4/20","2026/4/20",4),
    ("澎湖國際海上花火節煙火試放","2026/4/27","2026/4/27",4),
    ("澎湖國際海上花火節","2026/5/4","2026/8/25",4),
    ("澎大海沙灘音樂祭","2026/8/21","2026/8/23",4),
    ("菊島澎湖跨海馬拉松","2026/11/1","2026/11/1",3),
]

# ── 1. 資料 & 特徵（不含 IsActivity）─────────────────────────────────────────
print("載入資料...")
df_base = load_and_prepare()
df_feat  = add_temporal_features(df_base)

test_start  = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
train_start = pd.Timestamp(TRAIN_START)

train_df = df_feat.loc[train_start : test_start - pd.Timedelta(days=1)]
test_df  = df_feat.loc[test_start:]

feat_cols = [c for c in FEATURE_COLS if c != "IsActivity" and c in train_df.columns]
print(f"使用 {len(feat_cols)} 個特徵（不含 IsActivity）")

X_tr, enc = encode_for_xgboost(train_df[feat_cols], fit=True)
X_te, _   = encode_for_xgboost(test_df[feat_cols], encoder=enc, fit=False)

# ── 2. 重訓 XGBoost ────────────────────────────────────────────────────────────
print(f"\n重訓 XGBoost（Optuna {N_TRIALS} trials）...")
best_params, study, tune_time = tune_model(
    XGBoostModel, "XGBoost", X_tr, train_df["Revenue"],
    n_trials=N_TRIALS, seed=RANDOM_STATE,
)
print(f"最佳 CV RMSE: {study.best_value:,.0f}，耗時: {tune_time:.1f}s")

model = XGBoostModel(params=best_params)
model.fit(X_tr, train_df["Revenue"])

# ── 3. 全資料殘差 ─────────────────────────────────────────────────────────────
df_all = pd.concat([
    pd.DataFrame({"Revenue": train_df["Revenue"], "pred": model.predict(X_tr)}, index=train_df.index),
    pd.DataFrame({"Revenue": test_df["Revenue"],  "pred": model.predict(X_te)},  index=test_df.index),
])
df_all["residual"] = df_all["Revenue"] - df_all["pred"]

# ── 4. 活動日期對應 ───────────────────────────────────────────────────────────
print("\n建立活動日曆...")
cal = pd.DataFrame(_ACTIVITY_DATA, columns=["activity_name","start_date","end_date","tag"])
cal["start_date"] = pd.to_datetime(cal["start_date"])
cal["end_date"]   = pd.to_datetime(cal["end_date"])

act_dates: dict = {}
for _, row in cal.iterrows():
    name = row["activity_name"]
    for d in pd.date_range(row["start_date"], row["end_date"]):
        act_dates.setdefault(name, set()).add(d)

data_idx = set(df_all.index)
act_dates = {name: dates & data_idx for name, dates in act_dates.items()}

# 追風音樂燈光節：改用 Excel 實際標記日期（非 CSV 完整區間）
from src.data_loader import load_raw_data
_raw = load_raw_data()
if "ActivityName" in _raw.columns:
    _zf_dates = set(_raw.index[_raw["ActivityName"] == "澎湖追風音樂燈光節"]) & data_idx
    if _zf_dates:
        act_dates["澎湖追風音樂燈光節"] = _zf_dates
        print(f"追風音樂燈光節改用 Excel 標記天數：{len(_zf_dates)} 天")

# 排除可能造成共線性稀釋的旺季展覽活動
_EXCLUDE = {"石友會", "菊島鄉詩(西瀛畫會)", "澎湖嶋意象πⅡ"}
acts = [name for name, dates in act_dates.items() if len(dates) >= 3 and name not in _EXCLUDE]
print(f"資料期間內天數 ≥ 3 的活動共 {len(acts)} 個（已排除 {len(_EXCLUDE)} 個）")

# ── 5. Mann-Whitney U（殘差，同月份分層）────────────────────────────────────
resid_res = {}
for act in acts:
    act_idx  = act_dates[act]
    act_days = df_all[df_all.index.isin(act_idx)]
    months   = set(act_days.index.month)
    ctrl     = df_all[df_all.index.month.isin(months) & ~df_all.index.isin(act_idx)]
    if len(ctrl) < 5:
        ctrl = df_all[~df_all.index.isin(act_idx)]
    _, p = stats.mannwhitneyu(act_days["residual"].values, ctrl["residual"].values, alternative="two-sided")
    resid_res[act] = {
        "n":          len(act_days),
        "resid_diff": float(act_days["residual"].mean() - ctrl["residual"].mean()),
        "resid_p":    p,
    }

# ── 6. OLS ─────────────────────────────────────────────────────────────────────
ctrl_df = df_feat.loc[df_all.index, ["IsHoliday", "VocationTag", "WeekdayTag", "Month"]].copy()
for col in ["WeekdayTag", "Month"]:
    ctrl_df[col] = ctrl_df[col].astype(object)
ctrl_dummies = pd.get_dummies(ctrl_df[["WeekdayTag", "Month"]], drop_first=True, dtype=float)

iso = ctrl_df["IsHoliday"].astype(float)
voc = ctrl_df["VocationTag"]
voc = voc.cat.codes.astype(float) if hasattr(voc, "cat") else voc.astype(float)

act_col_map = {}
df_act_X = pd.DataFrame(index=df_all.index)
for i, act in enumerate(acts):
    col = f"a{i:03d}"
    df_act_X[col] = df_all.index.isin(act_dates[act]).astype(float)
    act_col_map[col] = act

X_ols = pd.concat([
    pd.DataFrame({"IsHoliday": iso, "VocationTag": voc}, index=df_all.index),
    ctrl_dummies, df_act_X,
], axis=1).astype(float)
X_ols = sm.add_constant(X_ols)
ols_fit = sm.OLS(df_all["Revenue"].astype(float), X_ols).fit(cov_type="HC3")

ols_res = {act_col_map[col]: {"ols_coef": ols_fit.params[col], "ols_p": ols_fit.pvalues[col]}
           for col in act_col_map}

# ── 7. 彙整 ──────────────────────────────────────────────────────────────────
def sig(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else ("." if p < 0.10 else "—"))

rows = []
for act in acts:
    if act not in resid_res or act not in ols_res:
        continue
    r, o = resid_res[act], ols_res[act]
    rs, os = sig(r["resid_p"]), sig(o["ols_p"])
    consistent = (r["resid_diff"] > 0) == (o["ols_coef"] > 0)
    rows.append({
        "活動名稱":  act,
        "天數":     r["n"],
        "殘差差值":  r["resid_diff"],
        "殘差顯著":  rs,
        "OLS係數":  o["ols_coef"],
        "OLS顯著":  os,
        "一致性":   "✓✓" if (rs in ("**","*") and os in ("**","*")) else ("✓" if consistent else "✗"),
    })

summary = pd.DataFrame(rows).sort_values("OLS係數", ascending=False).reset_index(drop=True)

W = 92
HDR = f"{'活動名稱':<28} {'天數':>4} {'殘差差值':>10} {'R顯著':>5} {'OLS係數':>10} {'O顯著':>5} {'一致':>5}"

print("\n" + "=" * W)
print("【正效益活動（OLS係數 > 0）】")
print(HDR); print("-" * W)
for _, r in summary[summary["OLS係數"] > 0].iterrows():
    print(f"{r['活動名稱']:<28} {r['天數']:>4} {r['殘差差值']:>+10,.0f} {r['殘差顯著']:>5} "
          f"{r['OLS係數']:>+10,.0f} {r['OLS顯著']:>5} {r['一致性']:>5}")

print()
print("【負效益活動（OLS係數 < 0）】")
print(HDR); print("-" * W)
for _, r in summary[summary["OLS係數"] <= 0].iterrows():
    print(f"{r['活動名稱']:<28} {r['天數']:>4} {r['殘差差值']:>+10,.0f} {r['殘差顯著']:>5} "
          f"{r['OLS係數']:>+10,.0f} {r['OLS顯著']:>5} {r['一致性']:>5}")

print("=" * W)
print(f"OLS R² = {ols_fit.rsquared:.4f}\n")

out = Path("outputs/results/activity_analysis_csv.csv")
summary.to_csv(out, index=False, encoding="utf-8-sig")
print(f"結果已存至 {out}")
print("完成！")
