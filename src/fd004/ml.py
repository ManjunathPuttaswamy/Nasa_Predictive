from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
import xgboost as xgb


@dataclass
class ModelResult:
    model_name: str
    train_rmse: float
    test_rmse: float
    test_mae: float
    test_r2: float
    y_true: np.ndarray
    y_pred: np.ndarray


class Trainer:
    def __init__(self, seed=42):
        self.models: Dict[str, object] = {}
        self.results: Dict[str, ModelResult] = {}
        self.seed = seed

    @staticmethod
    def _evaluate(y_true, y_pred, y_true_tr=None, y_pred_tr=None, model_name="") -> ModelResult:
        train_rmse = np.sqrt(mean_squared_error(y_true_tr, y_pred_tr)) if y_true_tr is not None else np.nan
        test_rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
        test_mae   = mean_absolute_error(y_true, y_pred)
        test_r2    = r2_score(y_true, y_pred)
        return ModelResult(model_name, train_rmse, test_rmse, test_mae, test_r2, np.asarray(y_true), np.asarray(y_pred))

    def train_linear(self, X_tr, y_tr, X_va, y_va) -> ModelResult:
        model = LinearRegression()
        model.fit(X_tr, y_tr)
        res = self._evaluate(y_va, model.predict(X_va), y_true_tr=y_tr, y_pred_tr=model.predict(X_tr), model_name='Linear Regression')
        self.models['linear'] = model
        self.results['linear'] = res
        return res

    def train_rf(self, X_tr, y_tr, X_va, y_va) -> ModelResult:
        rf = RandomForestRegressor(random_state=self.seed, n_jobs=-1)
        grid = {
            'n_estimators': [200],
            'max_depth': [12, 20],
            'min_samples_split': [5],
            'min_samples_leaf': [2]
        }
        gs = GridSearchCV(rf, grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        res = self._evaluate(y_va, best.predict(X_va), y_true_tr=y_tr, y_pred_tr=best.predict(X_tr), model_name='Random Forest')
        self.models['rf'] = best
        self.results['rf'] = res
        return res

    def train_xgb(self, X_tr, y_tr, X_va, y_va) -> ModelResult:
        model = xgb.XGBRegressor(random_state=self.seed, n_jobs=-1, objective='reg:squarederror')
        grid = {
            'n_estimators': [300],
            'max_depth': [5, 7],
            'learning_rate': [0.05, 0.1],
            'subsample': [0.8],
            'colsample_bytree': [0.8],
        }
        gs = GridSearchCV(model, grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        res = self._evaluate(y_va, best.predict(X_va), y_true_tr=y_tr, y_pred_tr=best.predict(X_tr), model_name='XGBoost')
        self.models['xgb'] = best
        self.results['xgb'] = res
        return res
