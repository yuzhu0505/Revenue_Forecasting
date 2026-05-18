import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from src.config import CATEGORICAL_FEATURES
from src.models.base_model import BaseModel


class CatBoostModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CatBoostModel":
        self.feature_names = list(X.columns)
        cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        self.model = CatBoostRegressor(
            random_seed=42,
            verbose=0,
            cat_features=cat_cols,
            **self.params,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.get_feature_importance(),
            index=self.feature_names,
        ).sort_values(ascending=False)
