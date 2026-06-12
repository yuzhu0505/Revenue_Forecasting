import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from src.config import CATEGORICAL_FEATURES
from src.models.base_model import BaseModel


class CatBoostModel(BaseModel):
    def fit(self, X: pd.DataFrame, y: pd.Series, eval_set=None) -> "CatBoostModel":
        self.feature_names = list(X.columns)
        cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        model_params = {**self.params}
        if eval_set is not None:
            model_params["od_type"] = "Iter"
            model_params["od_wait"] = 50
        self.model = CatBoostRegressor(
            random_seed=42,
            verbose=0,
            cat_features=cat_cols,
            **model_params,
        )
        self.model.fit(X, y, eval_set=eval_set)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        return pd.Series(
            self.model.get_feature_importance(),
            index=self.feature_names,
        ).sort_values(ascending=False)
