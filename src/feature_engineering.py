import numpy as np
import pandas as pd
from collections import defaultdict
from src.config import CATEGORICAL_FEATURES


def _build_holiday_aligned_lag(df: pd.DataFrame, holiday_name_s: pd.Series) -> pd.Series:
    """假日→去年同名假日同位置的 Revenue；非假日→Lag364（NaN 保持 NaN）。

    跨年修正：連假區塊（如 12/31~1/2）以區塊內最大年份為代表年，
    確保 2023-01-01 查找的是 2022-01-01 而非 2022-12-31。
    """
    lag364 = df["Revenue"].shift(364)
    is_holiday_s = holiday_name_s.notna() & (holiday_name_s != 0)

    hdays = df[is_holiday_s].copy().sort_index()
    if len(hdays) == 0:
        return lag364.rename("Revenue_Lag_Holiday_Pos")

    hdays["_hname"] = holiday_name_s.reindex(hdays.index)

    diff_days = pd.Series(hdays.index).diff().dt.days.fillna(2).values
    name_shift = hdays["_hname"].ne(hdays["_hname"].shift().fillna("")).values
    hdays["_block"] = np.cumsum((diff_days > 1) | name_shift)
    block_max_yr = {bid: grp.index.year.max()
                    for bid, grp in hdays.groupby("_block")}
    hdays["_yr"] = hdays["_block"].map(block_max_yr)

    holiday_ref: dict = {}
    for (hname, yr), grp in hdays.groupby(["_hname", "_yr"]):
        if pd.isna(hname):
            continue
        for pos, date in enumerate(sorted(grp.index)):
            holiday_ref[(hname, yr, pos)] = date

    hdays_map: dict = defaultdict(list)
    for (hname, yr, pos), date in holiday_ref.items():
        hdays_map[(hname, yr)].append(date)
    for k in hdays_map:
        hdays_map[k].sort()

    date_to_yr = dict(zip(hdays.index, hdays["_yr"]))
    revenue_s = df["Revenue"]

    preds = []
    for date in df.index:
        hname = holiday_name_s.loc[date] if date in holiday_name_s.index else pd.NA
        lag = lag364.loc[date] if date in lag364.index else np.nan

        if not pd.isna(hname) and hname != 0 and date in date_to_yr:
            yr = date_to_yr[date]
            days = hdays_map.get((hname, yr), [])
            if date in days:
                pos = days.index(date)
                ref = holiday_ref.get((hname, yr - 1, pos))
                if ref is not None and ref in revenue_s.index:
                    preds.append(revenue_s[ref])
                    continue
        preds.append(lag)

    return pd.Series(preds, index=df.index, name="Revenue_Lag_Holiday_Pos")


def _build_holiday_aligned_lag_rate(df: pd.DataFrame, holiday_name_s: pd.Series) -> pd.Series:
    """假日→去年同名假日同位置的 AverageRate；非假日→AverageRate.shift(364)。"""
    lag364 = df["AverageRate"].shift(364)
    is_holiday_s = holiday_name_s.notna() & (holiday_name_s != 0)

    hdays = df[is_holiday_s].copy().sort_index()
    if len(hdays) == 0:
        return lag364.rename("AverageRate_Lag_Holiday_Pos")

    hdays["_hname"] = holiday_name_s.reindex(hdays.index)

    diff_days = pd.Series(hdays.index).diff().dt.days.fillna(2).values
    name_shift = hdays["_hname"].ne(hdays["_hname"].shift().fillna("")).values
    hdays["_block"] = np.cumsum((diff_days > 1) | name_shift)
    block_max_yr = {bid: grp.index.year.max()
                    for bid, grp in hdays.groupby("_block")}
    hdays["_yr"] = hdays["_block"].map(block_max_yr)

    holiday_ref: dict = {}
    for (hname, yr), grp in hdays.groupby(["_hname", "_yr"]):
        if pd.isna(hname):
            continue
        for pos, date in enumerate(sorted(grp.index)):
            holiday_ref[(hname, yr, pos)] = date

    hdays_map: dict = defaultdict(list)
    for (hname, yr, pos), date in holiday_ref.items():
        hdays_map[(hname, yr)].append(date)
    for k in hdays_map:
        hdays_map[k].sort()

    date_to_yr = dict(zip(hdays.index, hdays["_yr"]))
    rate_s = df["AverageRate"]

    preds = []
    for date in df.index:
        hname = holiday_name_s.loc[date] if date in holiday_name_s.index else pd.NA
        lag = lag364.loc[date] if date in lag364.index else np.nan

        if not pd.isna(hname) and hname != 0 and date in date_to_yr:
            yr = date_to_yr[date]
            days = hdays_map.get((hname, yr), [])
            if date in days:
                pos = days.index(date)
                ref = holiday_ref.get((hname, yr - 1, pos))
                if ref is not None and ref in rate_s.index:
                    preds.append(rate_s[ref])
                    continue
        preds.append(lag)

    return pd.Series(preds, index=df.index, name="AverageRate_Lag_Holiday_Pos")


def _get_activity_name_series(df: pd.DataFrame) -> pd.Series:
    """取得 ActivityName（不含 ffill 污染，NaN = 無活動）。"""
    if "ActivityName" in df.columns:
        return df["ActivityName"]
    from src.data_loader import load_raw_data
    raw = load_raw_data()
    if "ActivityName" not in raw.columns:
        return pd.Series(dtype=object, index=df.index)
    return raw["ActivityName"].reindex(df.index)


_ACTIVITY_CALENDAR_CACHE = None


def _load_activity_calendar() -> dict:
    """從 activity_by_year 檔案建立 {date: set(activity_names)}，懶載入並快取。"""
    global _ACTIVITY_CALENDAR_CACHE
    if _ACTIVITY_CALENDAR_CACHE is not None:
        return _ACTIVITY_CALENDAR_CACHE
    from src.config import BASE_DIR
    path = BASE_DIR / "activity_by_year 以此為主.xlsx"
    if not path.exists():
        _ACTIVITY_CALENDAR_CACHE = {}
        return _ACTIVITY_CALENDAR_CACHE
    df = pd.read_excel(path)
    cal: dict = {}
    for _, r in df.iterrows():
        for d in pd.date_range(r["start_date"], r["end_date"]):
            cal.setdefault(d, set()).add(r["activity_name"])
    _ACTIVITY_CALENDAR_CACHE = cal
    return cal


def _get_holiday_name_series(df: pd.DataFrame) -> pd.Series:
    """取得 HolidayName（不含 ffill 污染）。

    若 df 裡已有 HolidayName（表示在 drop_unused_columns 之前呼叫），直接用；
    否則從原始 Excel 重新讀取，避免 drop_unused_columns 把它移除後才呼叫 add_temporal_features。
    """
    if "HolidayName" in df.columns:
        return df["HolidayName"]
    from src.data_loader import load_raw_data
    raw = load_raw_data()
    if "HolidayName" not in raw.columns:
        return pd.Series(dtype=object, index=df.index)
    return raw["HolidayName"].reindex(df.index)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    holiday_name_s = _get_holiday_name_series(df)

    # --- Date ---
    df["Month"] = df.index.month
    df["DayOfMonth"] = df.index.day

    # --- Holiday（HolidayName 無 ffill 污染，NaN = 非假日）---
    is_holiday = holiday_name_s.notna() & (holiday_name_s != 0)
    df["IsHoliday"] = is_holiday.astype(int)

    # --- IsActivity（顯著正效益活動=1，負效益活動與無活動=0）---
    activity_name_s = _get_activity_name_series(df)
    activity_name_s = activity_name_s.copy()
    # 補上 Excel 漏標的試放日
    _MISSING_TRIAL_DATES = [
        pd.Timestamp("2024-04-18"),
        pd.Timestamp("2025-04-28"),
    ]
    for d in _MISSING_TRIAL_DATES:
        if d in activity_name_s.index:
            activity_name_s.loc[d] = "澎湖國際海上花火節"
    # 清除 4 月中錯誤的花火節標記，保留確認正確的日期
    _KEEP_APRIL_FIREWORKS = pd.DatetimeIndex([
        *pd.date_range("2023-04-20", "2023-04-30"),
        pd.Timestamp("2024-04-18"),
        pd.Timestamp("2024-04-25"),
        pd.Timestamp("2025-04-28"),
        pd.Timestamp("2026-04-20"),
        pd.Timestamp("2026-04-27"),
    ])
    _wrong = (
        activity_name_s.eq("澎湖國際海上花火節") &
        (activity_name_s.index.month == 4) &
        ~activity_name_s.index.isin(_KEEP_APRIL_FIREWORKS)
    )
    activity_name_s[_wrong] = pd.NA
    _POSITIVE_ACTIVITIES = {
        "澎湖縣演藝廳春節公演",
        "澎湖國際海上花火節",
        "春之賞鷗季",
        "夏之石滬季（吉貝）",
        "澎湖國際鐵人三項賽",
        "七美星空音樂晚會",
    }
    df["IsActivity"] = activity_name_s.isin(_POSITIVE_ACTIVITIES).astype(int)

    # ConsecutiveHolidayDays：連假區塊總天數（非假日=0）
    holiday_mask = df["IsHoliday"] == 1
    blocks = (holiday_mask != holiday_mask.shift()).cumsum()
    block_sizes = blocks[holiday_mask].map(blocks[holiday_mask].value_counts())
    df["ConsecutiveHolidayDays"] = 0
    if holiday_mask.any():
        df.loc[holiday_mask, "ConsecutiveHolidayDays"] = block_sizes.values

    # DaysUntilNextHoliday / DaysSinceLastHoliday（vectorized）
    hd = pd.DatetimeIndex(df.index[holiday_mask])
    if len(hd) > 0:
        idx = df.index
        pos_next = np.searchsorted(hd, idx, side="right")
        pos_prev = pos_next - 1
        df["DaysUntilNextHoliday"] = np.where(
            pos_next < len(hd),
            (hd[np.minimum(pos_next, len(hd) - 1)] - idx).days,
            np.nan,
        ).astype(float)
        df["DaysSinceLastHoliday"] = np.where(
            pos_prev >= 0,
            (idx - hd[np.maximum(pos_prev, 0)]).days,
            np.nan,
        ).astype(float)
    else:
        df["DaysUntilNextHoliday"] = np.nan
        df["DaysSinceLastHoliday"] = np.nan

    # --- Lag features ---
    df["Revenue_Lag364"] = df["Revenue"].shift(364)
    df["Revenue_Lag182"] = df["Revenue"].shift(182)
    df["Revenue_Lag_Holiday_Pos"] = _build_holiday_aligned_lag(df, holiday_name_s)
    df["AverageRate_Lag364"] = df["AverageRate"].shift(364)
    df["AverageRate_YoY_Ratio"] = df["AverageRate"] / df["AverageRate_Lag364"].replace(0, np.nan)
    df["AverageRate_Lag_Holiday_Pos"] = _build_holiday_aligned_lag_rate(df, holiday_name_s)
    df["AverageRate_Holiday_Pos_Ratio"] = df["AverageRate"] / df["AverageRate_Lag_Holiday_Pos"].replace(0, np.nan)
    month_avg_rate = df.groupby(df.index.month)["AverageRate"].transform("mean")
    df["AverageRate_MonthRatio"] = df["AverageRate"] / month_avg_rate.replace(0, np.nan)


    # Revenue_SameMonthWeekday_Avg：去年同月同星期幾的平均
    yearly_avg = (
        df.assign(year=df.index.year, month=df.index.month, weekday=df["WeekdayTag"])
        .groupby(["year", "month", "weekday"])["Revenue"]
        .mean()
    )
    def _lookup(date):
        try:
            return yearly_avg.loc[(date.year - 1, date.month, df.loc[date, "WeekdayTag"])]
        except KeyError:
            return np.nan
    df["Revenue_SameMonthWeekday_Avg"] = [_lookup(d) for d in df.index]

    # --- 標記類別欄位（供各模型 native 處理）---
    # XGBoost 要求 category codes 必須是 int，不能是 float，所以先 astype(int)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.Categorical(df[col].astype(int))

    return df


def encode_for_xgboost(df: pd.DataFrame, encoder=None, fit: bool = True):
    """XGBoost native categorical: pd.Categorical dtype + enable_categorical=True in model."""
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if fit:
        cats_dict = {}
        for col in cat_cols:
            if not hasattr(df[col], "cat"):
                df[col] = pd.Categorical(df[col])
            cats_dict[col] = df[col].cat.categories
        return df, cats_dict
    else:
        for col in cat_cols:
            df[col] = pd.Categorical(df[col], categories=encoder[col])
        return df, encoder


def encode_for_lgbm(df: pd.DataFrame, encoder=None, fit: bool = True):
    """LightGBM ordinal: categories → integer codes, no categorical_feature hint."""
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if fit:
        cats_dict = {}
        for col in cat_cols:
            if not hasattr(df[col], "cat"):
                df[col] = pd.Categorical(df[col])
            cats_dict[col] = df[col].cat.categories
            df[col] = df[col].cat.codes
        return df, cats_dict
    else:
        for col in cat_cols:
            df[col] = pd.Categorical(df[col], categories=encoder[col]).codes
        return df, encoder


def encode_for_rf(df: pd.DataFrame) -> pd.DataFrame:
    """RF: pd.Categorical → int codes，NaN → 0（RF 不吃 NaN）
    IsActivity 對 RF 是雜訊（信號太弱），排除在外。"""
    df = df.drop(columns=["IsActivity"], errors="ignore").copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    for col in cat_cols:
        if hasattr(df[col], "cat"):
            df[col] = df[col].cat.codes
        else:
            df[col] = df[col].astype(int)
    return df.fillna(0)


def encode_for_catboost(df: pd.DataFrame):
    """CatBoost: string columns, cat_features= handled in CatBoostModel."""
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    for col in cat_cols:
        df[col] = df[col].astype(str)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    from src.config import FEATURE_COLS
    return [c for c in FEATURE_COLS if c in df.columns]
