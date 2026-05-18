from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import joblib


class BaseModel(ABC):
    def __init__(self, params: dict = None):
        self.params = params or {}
        self.model = None
        self.feature_names = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass

    @abstractmethod
    def get_feature_importance(self) -> pd.Series:
        pass

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
