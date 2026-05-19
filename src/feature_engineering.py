import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from src.config import CATEGORICAL_FEATURES


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Month"] = df.index.month

    # WeekdayTag: 1=Mon, 2=Tue, ..., 6=Sat, 7=Sun (pandas dayofweek: 0=Mon ... 6=Sun)
    # Day_Type: 0=平日(Mon-Thu + Sun), 1=旺日(Fri), 2=假日(Sat)
    # WeekdayTag 1-4=Mon-Thu → 平日(0), 5=Fri → 旺日(1), 6=Sat → 假日(2), 7=Sun → 平日(0)
    day_type_map = {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 2, 7: 0}
    df["Day_Type"] = df["WeekdayTag"].map(day_type_map).fillna(0).astype(int)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.Categorical(df[col])

    df["Revenue_Lag364"] = df["Revenue"].shift(364)

    return df


def encode_for_xgboost(df: pd.DataFrame, encoder=None, fit=True):
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df[cat_cols] = df[cat_cols].astype(str)
    if fit:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df[cat_cols] = encoder.fit_transform(df[cat_cols])
    else:
        df[cat_cols] = encoder.transform(df[cat_cols])
    df[cat_cols] = df[cat_cols].astype(float)
    return df, encoder


def encode_for_lgbm(df: pd.DataFrame, label_encoders: dict = None, fit: bool = True):
    """Remap categoricals to consecutive 0-based integers as LightGBM requires."""
    from sklearn.preprocessing import LabelEncoder
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if fit:
        label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    else:
        for col in cat_cols:
            le = label_encoders[col]
            df[col] = le.transform(df[col].astype(str))
    return df, label_encoders


def encode_for_catboost(df: pd.DataFrame):
    df = df.copy()
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    for col in cat_cols:
        df[col] = df[col].astype(str)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != "Revenue"]
