import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from src.models.base_model import BaseModel


class LGBMModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None,
            categorical_feature=None) -> "LGBMModel":
        self.feature_names = list(X.columns)
        self.model = LGBMRegressor(
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **self.params,
        )
        fit_kwargs = {}
        if categorical_feature:
            fit_kwargs["categorical_feature"] = categorical_feature
        self.model.fit(X, y, sample_weight=sample_weight, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)
