import pandas as pd
from src.config import DATA_PATH, TRAIN_START, DATA_END, DROP_COLUMNS

def load_raw_data(path=None) -> pd.DataFrame:
    path = path or DATA_PATH
    df = pd.read_excel(path)
    df["StayDate"] = pd.to_datetime(df["StayDate"])
    df = df.sort_values("StayDate").set_index("StayDate")
    df = df.loc[TRAIN_START:DATA_END]
    return df


def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    df = df.reindex(full_idx)
    df.index.name = "StayDate"

    # Revenue：線性插值取代補 0，消除缺失天的假零值
    if "Revenue" in df.columns:
        df["Revenue"] = df["Revenue"].interpolate(method="linear").fillna(0)

    # 其他數量欄位：無訂單天填 0
    zero_fill_cols = ["AvailableQuantity", "StopSellCount",
                      "ReservationCount", "RoomCount", "RoomNights"]
    for col in zero_fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # 房價欄位：前向填補後再後向填補（保持合理的市場定價）
    rate_cols = ["AverageRate", "MinimumRate", "MaximumRate"]
    for col in rate_cols:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    # HotelId 補齊
    if "HotelId" in df.columns:
        df["HotelId"] = df["HotelId"].ffill().bfill()

    # Tag 欄位（WeekdayTag 根據日期重新計算，其他 ffill）
    _day_map = {0: 0, 1: 0, 2: 0, 3: 0, 4: 2, 5: 3, 6: 1}
    df["WeekdayTag"] = df.index.dayofweek.map(_day_map)

    tag_cols = ["HolidayTag", "VocationTag", "ActivityTag"]
    name_cols = ["WeekdayName", "HolidayName", "VocationName", "ActivityName"]
    for col in tag_cols:
        if col in df.columns:
            df[col] = df[col].ffill().fillna(0)
    # name_cols: no ffill — preserve NaN so HolidayName.notna() correctly identifies holidays
    # (ffill would pollute non-holiday days with the previous holiday's name)

    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def load_and_prepare(path=None) -> pd.DataFrame:
    df = load_raw_data(path)
    df = fill_missing_dates(df)
    df = drop_unused_columns(df)
    return df
