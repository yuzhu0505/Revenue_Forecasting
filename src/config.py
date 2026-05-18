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
    "WeekdayName", "HolidayName", "VocationName", "CelebrationName", "ActivityName",
]

CATEGORICAL_FEATURES = [
    "WeekdayTag", "HolidayTag", "VocationTag", "CelebrationTag", "ActivityTag",
    "Month", "Day_Type",
]

CONTROLLABLE_FEATURES = [
    "AverageRate", "MinimumRate", "MaximumRate", "StopSellCount", "AvailableQuantity",
]

# WeekdayTag → Day_Type mapping
# WeekdayTag: 1=Mon, 2=Tue, 3=Wed, 4=Thu, 5=Fri, 6=Sat, 7=Sun (需依實際資料確認)
# Day_Type: 0=平日(Sun-Thu), 1=旺日(Fri), 2=假日(Sat)
# 待 data_loader 確認 WeekdayTag 對應關係後由 feature_engineering 動態推算

N_TRIALS = 50
CV_N_SPLITS = 5
RANDOM_STATE = 42
