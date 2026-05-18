import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from src.models.base_model import BaseModel


class XGBoostModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostModel":
        self.feature_names = list(X.columns)
        self.model = XGBRegressor(
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            **self.params,
        )
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)
