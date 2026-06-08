import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.models.base_model import BaseModel


class RandomForestModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series,
            sample_weight=None) -> "RandomForestModel":
        self.feature_names = list(X.columns)
        self.model = RandomForestRegressor(
            n_jobs=-1,
            random_state=42,
            **self.params,
        )
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)
