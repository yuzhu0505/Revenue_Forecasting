from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Revenue_ER-DH.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"

TRAIN_START = "2022-06-01"
DATA_END = "2026-04-30"
TEST_MONTHS = 3

DROP_COLUMNS = [
    "ReservationCount", "RoomCount", "RoomNights", "HotelId",
    "WeekdayName", "HolidayName", "VocationName", "ActivityName",
    "ActivityTag",
]

CATEGORICAL_FEATURES = [
    "WeekdayTag", "VocationTag", "Month",
]

CONTROLLABLE_FEATURES = [
    "AverageRate", "MinimumRate", "MaximumRate",
]

FEATURE_COLS = [
    "Month", "WeekdayTag", "DayOfMonth",
    "IsHoliday", "ConsecutiveHolidayDays",
    "DaysUntilNextHoliday", "DaysSinceLastHoliday",
    "VocationTag",
    "IsActivity",
    "AverageRate", "MinimumRate", "MaximumRate",
    "Revenue_Lag364", "Revenue_Lag182",
    "Revenue_Lag_Holiday_Pos", "Revenue_SameMonthWeekday_Avg",
    "AverageRate_YoY_Ratio", "AverageRate_MonthRatio",
]

N_TRIALS = 50
CV_N_SPLITS = 5
RANDOM_STATE = 42
