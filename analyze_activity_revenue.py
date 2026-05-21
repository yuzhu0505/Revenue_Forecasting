"""
澎湖觀光活動對營收影響分析（獨立腳本，可執行後刪除）

輸出：
  outputs/activity_analysis/day_level.csv       — 每天 × 活動的營收增幅
  outputs/activity_analysis/activity_summary.csv — 每個活動的平均增幅摘要
"""
import sys
import io
import re
import warnings
import calendar
from pathlib import Path
from datetime import date, timedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import datetime as _dt
import pandas as pd
import numpy as np
from docx import Document

from src.data_loader import load_and_prepare

ROC_TO_AD = {112: 2023, 113: 2024, 114: 2025, 115: 2026}
OUT_DIR = Path("outputs/activity_analysis")

# ── 活動正式名稱對應（關鍵字 → 正式名稱，順序決定優先級）──────────
KEYWORD_CANONICAL = [
    ("花火節",      "澎湖國際海上花火節"),
    ("追風音樂",    "澎湖追風音樂燈光節"),
    ("春節公演",    "澎湖縣演藝廳春節公演"),
    ("演藝廳春節",  "澎湖縣演藝廳春節公演"),
    ("跨海馬拉松",  "菊島澎湖跨海馬拉松"),
    ("石滬季",      "夏之石滬季（吉貝）"),
    ("奇岩季",      "澎湖奇岩季"),
    ("龍舟競賽",    "澎湖龍舟競賽"),
    ("101K",        "澎湖跳島101K自行車"),
    ("鐵人三項",    "澎湖國際鐵人三項賽"),
    ("泳渡澎湖灣",  "泳渡澎湖灣"),
    ("賞鷗季",      "春之賞鷗季"),
    ("帆船錦標賽",  "全國帆船錦標賽"),
    ("童玩節",      "童玩節"),
    ("大行軍",      "澎湖大行軍"),
    ("自行車領騎",  "澎湖自行車領騎服務"),
    ("博物館月",    "澎湖博物館月"),
    ("美術館月",    "澎湖美術館月"),
    ("七美星空",    "七美星空音樂晚會"),
    ("七美璀璨",    "七美星空音樂晚會"),
    ("牽罟趣",      "澎湖林投牽罟趣"),
    ("撸魚栽",      "澎湖成功撸魚栽樂"),
    ("乞龜",        "元宵乞龜活動"),
    ("青少年棒球",  "菊島盃全國青少年棒球錦標賽"),
    ("少年棒球",    "菊島盃(全)國(際)少年棒球錦標賽"),
    ("慢速壘球",    "菊島盃全國慢速壘球邀請賽"),
    ("Xiao Lang",   "澎湖夏日花火大會"),
    ("夏日花火",    "澎湖夏日花火大會"),
    ("鹹水煙",      "澎湖鹹水煙藝術季"),
    ("訪古季",      "澎湖訪古季"),
]


ACTIVITY_TAG_MAP = {
    # Tag 4: 大型年度旅遊節慶
    "澎湖國際海上花火節":              4,
    "澎湖追風音樂燈光節":              4,
    # Tag 3: 體育競技賽事
    "菊島澎湖跨海馬拉松":              3,
    "菊島澎湖跨馬拉松-望安場嘉年華活動": 3,
    "澎湖國際鐵人三項賽":              3,
    "澎湖跳島101K自行車":              3,
    "澎湖龍舟競賽":                    3,
    "全國帆船錦標賽":                   3,
    "菊島盃全國青少年棒球錦標賽":         3,
    "菊島盃(全)國(際)少年棒球錦標賽":    3,
    "菊島盃全國慢速壘球邀請賽":           3,
    "全國自由盃桌球錦標賽":              3,
    "全國中小學師生手球錦標賽":           3,
    "全國小學籃球冬季聯賽":              3,
    "泳渡澎湖灣":                      3,
    "年年有魚主題路跑":                  3,
    # Tag 2: 地方文化體驗/節慶
    "澎湖縣演藝廳春節公演":              2,
    "元宵乞龜活動":                    2,
    "澎湖訪古季":                      2,
    "春之賞鷗季":                      2,
    "澎湖奇岩季":                      2,
    "夏之石滬季（吉貝）":               2,
    "澎湖林投牽罟趣":                   2,
    "澎湖成功撸魚栽樂":                 2,
    "澎湖大行軍":                      2,
    "七美星空音樂晚會":                 2,
    "澎湖夏日花火大會":                 2,
    "澎湖鹹水煙藝術季":                 2,
    "春時、村食，澎湖旅讀節":            2,
    "聖誕活動":                        2,
    "澎湖黃金海岸音樂嘉年華活動":        2,
    "Like澎湖嶼龜同行活動":            2,
    "童玩節":                          2,
    "澎湖吸館-音樂市集活動":            2,
    # 其餘未命中 → default Tag 1（展覽/靜態活動）
}

TAG_META = {
    1: ("ED7D31", "藝文展覽/靜態室內"),
    2: ("70AD47", "地方文化體驗/節慶"),
    3: ("0070C0", "體育競技賽事"),
    4: ("FFC000", "大型年度旅遊節慶"),
}


def get_canonical(name: str) -> str:
    for keyword, canonical in KEYWORD_CANONICAL:
        if keyword in name:
            return canonical
    # 自動去年份前綴（學年度 > 年度 > 年，順序確保長匹配優先）
    clean = re.sub(r"^(20\d{2}|1\d{2}學年度|1\d{2}年度?)", "", name).strip()
    return clean or name


# ── 載入活動資料 ──────────────────────────────────────────────────

def load_xlsx_115(path):
    df = pd.read_excel(path, sheet_name=0, header=None)
    rows = []
    for i in range(3, 36):
        if i >= len(df):
            break
        name, date_val = df.iloc[i, 1], df.iloc[i, 2]
        if pd.isna(name) or pd.isna(date_val):
            continue
        rows.append((str(name).strip(), str(date_val).strip()))
    return rows


def load_xlsx_114(path):
    df = pd.read_excel(path, sheet_name=0, header=None)
    rows = []
    for i in range(1, 6):
        if i >= len(df):
            break
        name, date_val = df.iloc[i, 1], df.iloc[i, 2]
        if pd.isna(name):
            continue
        # Excel auto-converts date cells to datetime; keep only month/day
        if isinstance(date_val, (pd.Timestamp, _dt.datetime, _dt.date)):
            date_str = f"{date_val.month}月{date_val.day}日"
        else:
            date_str = str(date_val).strip()
        rows.append((str(name).strip(), date_str))
    return rows


def load_docx(path):
    doc = Document(path)
    table = doc.tables[0]
    rows = []
    for row in table.rows[1:]:
        name = row.cells[1].text.strip()
        date_str = row.cells[2].text.strip()
        if name:
            rows.append((name, date_str))
    return rows


# ── 日期解析 ──────────────────────────────────────────────────────

def _month_all_days(year, m1, m2):
    days = []
    for mo in range(m1, m2 + 1):
        last = calendar.monthrange(year, mo)[1]
        for d in range(1, last + 1):
            try:
                days.append(date(year, mo, d))
            except ValueError:
                pass
    return days


def parse_dates(date_str: str, default_year: int) -> list:
    if not date_str or date_str.lower() == "nan":
        return []

    s = date_str.replace("～", "~").replace("〜", "~").replace("－", "-")
    results = set()

    # 取得民國年（若字串中明確帶有）
    year = default_year
    m = re.search(r"(\d{2,3})年", s)
    if m:
        roc = int(m.group(1))
        year = ROC_TO_AD.get(roc, roc + 1911)

    # Pattern A: 113.6.10 / 113/6/10
    for m in re.finditer(r"\b(\d{2,3})[./](\d{1,2})[./](\d{1,2})\b", s):
        roc = int(m.group(1))
        y = ROC_TO_AD.get(roc, roc + 1911)
        try:
            results.add(date(y, int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass

    # Pattern B: X月Y日至/~/-X月Z日 (cross-month range)
    for m in re.finditer(
        r"(\d{1,2})月(\d{1,2})日\s*[至~\-]\s*(\d{1,2})月(\d{1,2})日", s
    ):
        try:
            start = date(year, int(m.group(1)), int(m.group(2)))
            end   = date(year, int(m.group(3)), int(m.group(4)))
            if end < start:
                end = end.replace(year=year + 1)
            cur = start
            while cur <= end:
                results.add(cur)
                cur += timedelta(days=1)
        except ValueError:
            pass

    # Pattern C: X月Y日~Z日 or X月Y~Z (same-month range, with or without 日)
    for m in re.finditer(r"(\d{1,2})月(\d{1,2})日?\s*[~\-至]+\s*(\d{1,2})日?", s):
        mo, d1, d2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d1 <= 31 and 1 <= d2 <= 31:
            for d in range(d1, d2 + 1):
                try:
                    results.add(date(year, mo, d))
                except ValueError:
                    pass

    # Pattern D: X月Y日 (single days — catches all after ranges already handled)
    for m in re.finditer(r"(\d{1,2})月(\d{1,2})日", s):
        try:
            results.add(date(year, int(m.group(1)), int(m.group(2))))
        except ValueError:
            pass

    # Pattern E: X月至Y月 (whole-month range)
    for m in re.finditer(r"(\d{1,2})月[至~]+(\d{1,2})月", s):
        results.update(_month_all_days(year, int(m.group(1)), int(m.group(2))))

    # Pattern F: X~Y月 or X-Y月 (ROC-year month range)
    for m in re.finditer(r"(\d{1,2})[~\-](\d{1,2})月", s):
        m1, m2 = int(m.group(1)), int(m.group(2))
        if 1 <= m1 <= 12 and 1 <= m2 <= 12 and m1 <= m2:
            results.update(_month_all_days(year, m1, m2))

    # Pattern G: M/D-M/D or M/D (slash-separated Chinese date, ignores weekday annotations)
    for m in re.finditer(r"(\d{1,2})/(\d{1,2})\s*[-~至]\s*(\d{1,2})/(\d{1,2})", s):
        try:
            start = date(year, int(m.group(1)), int(m.group(2)))
            end   = date(year, int(m.group(3)), int(m.group(4)))
            if end < start:
                end = end.replace(year=year + 1)
            cur = start
            while cur <= end:
                results.add(cur)
                cur += timedelta(days=1)
        except ValueError:
            pass
    for m in re.finditer(r"(\d{1,2})/(\d{1,2})(?!\s*[-~至])", s):
        try:
            results.add(date(year, int(m.group(1)), int(m.group(2))))
        except ValueError:
            pass

    # Pattern H: XXX年M月 only (no day) → all days in that month
    for m in re.finditer(r"(\d{2,3})年(\d{1,2})月(?!\d)", s):
        y = ROC_TO_AD.get(int(m.group(1)), int(m.group(1)) + 1911)
        mo = int(m.group(2))
        if 1 <= mo <= 12:
            results.update(_month_all_days(y, mo, mo))

    # Pattern I: bare "X月" (no year, no day) — fallback when nothing else matched
    if not results:
        for m in re.finditer(r"(\d{1,2})月(?!\d|至|~)", s):
            mo = int(m.group(1))
            if 1 <= mo <= 12:
                results.update(_month_all_days(year, mo, mo))

    return sorted(results)


# ── Word 分類表 ───────────────────────────────────────────────────

def _set_cell_bg(cell, hex_color: str):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def generate_word_doc(summary_df: pd.DataFrame, out_path: Path):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_ALIGN_VERTICAL

    doc = Document()
    doc.core_properties.title = "澎湖觀光活動分類表"

    # 設定頁面為橫向 A4
    section = doc.sections[0]
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = section.right_margin = Cm(1.5)
    section.top_margin = section.bottom_margin = Cm(1.5)

    title_para = doc.add_heading("澎湖觀光活動分類表", level=1)
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    legend_para = doc.add_paragraph()
    legend_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for tag, (hex_c, label) in TAG_META.items():
        run = legend_para.add_run(f"  Tag {tag}：{label}  ")
        run.font.size = Pt(10)
        run.font.bold = True
        r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
        run.font.color.rgb = RGBColor(r, g, b)
    doc.add_paragraph()

    headers = ["Tag", "類型", "活動名稱", "出現年份", "分析天數",
               "平均增幅 (%)", "中位增幅 (%)"]
    col_widths = [Cm(1.2), Cm(3.8), Cm(6.5), Cm(3.8), Cm(2.0), Cm(2.8), Cm(2.8)]

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    # 標題列
    hdr_row = table.rows[0]
    for i, (h, w) in enumerate(zip(headers, col_widths)):
        cell = hdr_row.cells[i]
        cell.width = w
        cell.text = h
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        run = cell.paragraphs[0].runs[0]
        run.font.bold = True
        run.font.size = Pt(10)
        _set_cell_bg(cell, "D9D9D9")

    # 資料列（按 tag 排序，同 tag 內依平均增幅降序）
    sorted_df = summary_df.sort_values(
        ["tag", "avg_pct_increase"], ascending=[True, False]
    ).reset_index(drop=True)

    for _, row in sorted_df.iterrows():
        tag = int(row["tag"])
        hex_c, type_label = TAG_META.get(tag, ("FFFFFF", "未分類"))
        # 淡化底色（混合白色，50%）
        r = (int(hex_c[0:2], 16) + 255) // 2
        g = (int(hex_c[2:4], 16) + 255) // 2
        b = (int(hex_c[4:6], 16) + 255) // 2
        light_hex = "%02X%02X%02X" % (r, g, b)

        tr = table.add_row()
        values = [
            str(tag),
            type_label,
            str(row["activity_name"]),
            str(row["years"]),
            str(int(row["n_days_analyzed"])),
            f"{row['avg_pct_increase']:+.1f}%",
            f"{row['median_pct_increase']:+.1f}%",
        ]
        aligns = [
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ]
        for i, (val, align, w) in enumerate(zip(values, aligns, col_widths)):
            cell = tr.cells[i]
            cell.width = w
            cell.text = val
            cell.paragraphs[0].alignment = align
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            run = cell.paragraphs[0].runs[0]
            run.font.size = Pt(9)
            _set_cell_bg(cell, light_hex)

    doc.save(out_path)
    print(f"  → 活動分類表.docx 已儲存：{out_path}")


# ── 主程式 ────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("載入營收資料...")
    rev = load_and_prepare()["Revenue"]
    rev.index = pd.DatetimeIndex(rev.index)
    print(f"  期間: {rev.index[0].date()} ~ {rev.index[-1].date()}, {len(rev)} 天")

    sources = [
        ("data/115年澎湖縣觀光活動計畫表.xlsx", 2026, "xlsx115"),
        ("data/114年澎湖縣觀光活動計畫表.xlsx", 2025, "xlsx114"),
        ("data/113年澎湖縣觀光活動計畫表.docx", 2024, "docx"),
        ("data/112年澎湖縣觀光活動計畫表.docx", 2023, "docx"),
    ]

    activities = []  # (name, year, [date, ...])
    for path, year, kind in sources:
        print(f"\n解析 {path}...")
        if kind == "xlsx115":
            raw = load_xlsx_115(path)
        elif kind == "xlsx114":
            raw = load_xlsx_114(path)
        else:
            raw = load_docx(path)

        for name, date_str in raw:
            dates = parse_dates(date_str, year)
            if dates:
                activities.append((name, year, dates))
                print(f"  [{year}] {name[:32]:<32} → {len(dates):3d} 天 "
                      f"({dates[0]}~{dates[-1]})")
            else:
                print(f"  [SKIP][{year}] {name[:32]}: 無法解析 '{date_str[:40]}'")

    # 逐天計算增幅
    # 基準：同年同月，排除「本活動自己的日期」（不排除所有活動日，
    # 否則幾乎整年都是活動日，導致基準不足）
    print("\n計算營收增幅...")
    day_rows = []
    for activity_name, src_year, dates in activities:
        # 本活動日期的 Timestamp 集合
        this_activity_ts = set(pd.Timestamp(d) for d in dates)

        for d in dates:
            ts = pd.Timestamp(d)
            if ts not in rev.index:
                continue
            actual = rev[ts]
            # 基準：同年同月、排除本活動自己的日期
            mask = (
                (rev.index.year == d.year) &
                (rev.index.month == d.month) &
                (~rev.index.isin(this_activity_ts))
            )
            baseline_days = rev[mask]
            if len(baseline_days) < 3:
                continue
            baseline = baseline_days.mean()
            pct = (actual - baseline) / baseline * 100
            day_rows.append({
                "date":              d,
                "year":              d.year,
                "activity_name":     activity_name,
                "actual_revenue":    round(actual, 0),
                "baseline_revenue":  round(baseline, 0),
                "pct_increase":      round(pct, 2),
            })

    day_df = pd.DataFrame(day_rows).sort_values(["activity_name", "year", "date"])
    # 加入正式名稱欄（用於合併）
    day_df["canonical_name"] = day_df["activity_name"].apply(get_canonical)
    day_df.to_csv(OUT_DIR / "day_level.csv", index=False, encoding="utf-8-sig")
    print(f"  → day_level.csv: {len(day_df)} 行")

    # ── 逐年摘要（保留細節，命名為 by_year）────────────────────────
    by_year_rows = []
    for activity_name, src_year, dates in activities:
        sub = day_df[
            (day_df["activity_name"] == activity_name) &
            (day_df["year"] == (dates[0].year if dates else src_year))
        ]
        if sub.empty:
            continue
        by_year_rows.append({
            "canonical_name":     get_canonical(activity_name),
            "activity_name":      activity_name,
            "year":               src_year,
            "n_days_analyzed":    len(sub),
            "avg_pct_increase":   round(sub["pct_increase"].mean(), 2),
            "median_pct_increase": round(sub["pct_increase"].median(), 2),
            "date_range":         f"{sub['date'].min()} ~ {sub['date'].max()}",
        })
    by_year_df = (
        pd.DataFrame(by_year_rows)
        .sort_values("avg_pct_increase", ascending=False)
        .reset_index(drop=True)
    )
    by_year_df.to_csv(OUT_DIR / "activity_by_year.csv", index=False, encoding="utf-8-sig")
    print(f"  → activity_by_year.csv: {len(by_year_df)} 筆")

    # ── 合併摘要（同一活動跨年合併）────────────────────────────────
    grouped_rows = []
    for canonical, grp in day_df.groupby("canonical_name", sort=False):
        years_list = sorted(grp["year"].unique().tolist())
        grouped_rows.append({
            "activity_name":       canonical,
            "years":               ", ".join(str(y) for y in years_list),
            "n_days_analyzed":     len(grp),
            "avg_pct_increase":    round(grp["pct_increase"].mean(), 2),
            "median_pct_increase": round(grp["pct_increase"].median(), 2),
            "date_range":          f"{grp['date'].min()} ~ {grp['date'].max()}",
        })

    summary_df = (
        pd.DataFrame(grouped_rows)
        .sort_values("avg_pct_increase", ascending=False)
        .reset_index(drop=True)
    )

    # ── 加入 tag 欄 ──────────────────────────────────────────────
    summary_df["tag"] = summary_df["activity_name"].map(
        lambda n: ACTIVITY_TAG_MAP.get(n, 1)
    )
    by_year_df["tag"] = by_year_df["canonical_name"].map(
        lambda n: ACTIVITY_TAG_MAP.get(n, 1)
    )

    summary_df.to_csv(OUT_DIR / "activity_summary.csv", index=False, encoding="utf-8-sig")
    by_year_df.to_csv(OUT_DIR / "activity_by_year.csv", index=False, encoding="utf-8-sig")
    print(f"  → activity_summary.csv: {len(summary_df)} 個活動（合併跨年，含 tag）")
    print(f"  → activity_by_year.csv: {len(by_year_df)} 筆（含 tag）")

    # ── 輸出 date → activity_tag（供 ML pipeline 使用）──────────
    day_df["tag"] = day_df["canonical_name"].map(lambda n: ACTIVITY_TAG_MAP.get(n, 1))
    date_tag = (
        day_df.groupby("date")["tag"].max()  # 同天多活動取最大（最重要）tag
        .reset_index()
        .rename(columns={"tag": "activity_tag"})
    )
    full_dates = pd.DataFrame({
        "date": pd.date_range(rev.index.min(), rev.index.max(), freq="D").date
    })
    date_tag = (
        full_dates.merge(date_tag, on="date", how="left")
        .fillna({"activity_tag": 0})
        .astype({"activity_tag": int})
    )
    date_tag.to_csv(OUT_DIR / "date_tag.csv", index=False, encoding="utf-8-sig")
    print(f"  → date_tag.csv: {len(date_tag)} 天，tag 分佈：")
    print("    " + str(date_tag["activity_tag"].value_counts().sort_index().to_dict()))

    print("\n── 營收增幅最高的前 20 個活動（合併跨年）──")
    cols = ["activity_name", "years", "tag", "n_days_analyzed", "avg_pct_increase", "median_pct_increase"]
    print(summary_df.head(20)[cols].to_string(index=False))

    # ── 輸出 Word 分類表 ─────────────────────────────────────────
    print("\n生成 Word 分類表...")
    generate_word_doc(summary_df, OUT_DIR / "活動分類表.docx")

    print(f"\n輸出目錄: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
