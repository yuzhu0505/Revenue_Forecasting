import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from src.config import CATEGORICAL_FEATURES
from src.models.base_model import BaseModel


class LGBMModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> "LGBMModel":
        self.feature_names = list(X.columns)
        cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        self.model = LGBMRegressor(
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **self.params,
        )
        self.model.fit(X, y, categorical_feature=cat_cols)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)
