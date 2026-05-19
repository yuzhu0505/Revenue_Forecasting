import time
import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from src.config import N_TRIALS, CV_N_SPLITS, CATEGORICAL_FEATURES, RANDOM_STATE

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _xgboost_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }


def _lgbm_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        # Tightened: leaf-wise growth; 31 leaves on ~1,300 samples is already very expressive
        "num_leaves": trial.suggest_int("num_leaves", 15, 31),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        # Raised floor: each leaf must cover at least 50 samples to prevent memorisation
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 200),
        # min_split_gain prunes splits that don't improve the objective meaningfully
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 2.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }


def _catboost_space(trial):
    return {
        "iterations": trial.suggest_int("iterations", 100, 1000),
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-8, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
    }


PARAM_SPACES = {
    "XGBoost": _xgboost_space,
    "LightGBM": _lgbm_space,
    "CatBoost": _catboost_space,
}


def tune_model(model_class, model_name: str, X_train, y_train,
               n_trials: int = N_TRIALS) -> tuple:
    param_fn = PARAM_SPACES[model_name]
    tscv = TimeSeriesSplit(n_splits=CV_N_SPLITS)

    def objective(trial):
        params = param_fn(trial)
        fold_rmses = []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr = X_train.iloc[train_idx]
            y_tr = y_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_val = y_train.iloc[val_idx]

            m = model_class(params=params)
            m.fit(X_tr, y_tr)
            preds = m.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            fold_rmses.append(rmse)
        return np.mean(fold_rmses)

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    start = time.time()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    training_time = time.time() - start

    return study.best_params, study, training_time
