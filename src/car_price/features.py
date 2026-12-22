"""Feature engineering and candidate models. Everything learned from data is in a Pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from .config import Settings

CATEGORICAL = ["Fuel_Type", "Selling_type", "Transmission", "Vehicle_Type"]
NUMERIC_RAW = ["Present_Price", "age", "Driven_kms", "Owner"]
NUMERIC_LOG = ["log_present_price", "age", "log_kms", "Owner"]


class VehicleFeatures(TransformerMixin, BaseEstimator):
    """Derive age and log features. The reference year is frozen, never the current date."""

    def __init__(self, reference_year: int):
        self.reference_year = reference_year

    def fit(self, X: pd.DataFrame, y=None) -> VehicleFeatures:
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["age"] = (self.reference_year - out["Year"]).clip(lower=0).astype(float)
        out["log_present_price"] = np.log(out["Present_Price"])
        out["log_kms"] = np.log1p(out["Driven_kms"])
        return out


class DepreciationRule(RegressorMixin, BaseEstimator):
    """Business rule: price = new price x (1 - r) ** age, with one yearly rate r."""

    def __init__(self, reference_year: int):
        self.reference_year = reference_year

    def _age(self, X: pd.DataFrame) -> np.ndarray:
        return (self.reference_year - X["Year"]).clip(lower=0).to_numpy(float)

    def fit(self, X: pd.DataFrame, y) -> DepreciationRule:
        age = self._age(X)
        used = age > 0
        yearly = np.log(np.asarray(y)[used] / X["Present_Price"].to_numpy()[used]) / age[used]
        self.log_retention_ = float(np.median(yearly)) if used.any() else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["Present_Price"].to_numpy() * np.exp(self.log_retention_ * self._age(X))


class SegmentedRegressor(RegressorMixin, BaseEstimator):
    """One independent copy of `estimator` per vehicle type."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y) -> SegmentedRegressor:
        y = np.asarray(y)
        self.models_ = {}
        for segment in sorted(X["Vehicle_Type"].unique()):
            mask = (X["Vehicle_Type"] == segment).to_numpy()
            self.models_[segment] = clone(self.estimator).fit(X[mask], y[mask])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.full(len(X), np.nan)
        for segment, model in self.models_.items():
            mask = (X["Vehicle_Type"] == segment).to_numpy()
            if mask.any():
                out[mask] = model.predict(X[mask])
        return out


def _pipeline(model, numeric: list[str], reference_year: int, with_name: bool = False) -> Pipeline:
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False
    )
    blocks = [("num", StandardScaler(), numeric), ("cat", encoder, CATEGORICAL)]
    if with_name:
        # Out-of-fold target encoding: the only safe way to use a column with rare values.
        name_encoder = TargetEncoder(
            target_type="continuous", cv=KFold(5, shuffle=True, random_state=0)
        )
        blocks.append(("name", name_encoder, ["Car_Name"]))
    return Pipeline(
        [
            ("features", VehicleFeatures(reference_year)),
            ("encode", ColumnTransformer(blocks)),
            ("model", model),
        ]
    )


def log_target(regressor) -> TransformedTargetRegressor:
    """Learn log(price); predictions are returned in the original unit."""
    return TransformedTargetRegressor(regressor, func=np.log, inverse_func=np.exp)


def _ridge() -> RidgeCV:
    return RidgeCV(alphas=np.logspace(-2, 3, 16))


def candidates(reference_year: int, cfg: Settings) -> dict:
    """Candidate models ordered from the simplest to the most complex."""

    def tuned(model, grid: dict) -> GridSearchCV:
        inner = KFold(cfg.inner_splits, shuffle=True, random_state=cfg.seed)
        return GridSearchCV(model, grid, cv=inner, scoring="neg_mean_absolute_error")

    forest = RandomForestRegressor(n_estimators=cfg.n_trees, random_state=cfg.seed)
    boosting = GradientBoostingRegressor(
        n_estimators=cfg.n_trees, subsample=0.8, random_state=cfg.seed
    )
    ry = reference_year
    log_ridge = log_target(_pipeline(_ridge(), NUMERIC_LOG, ry))
    return {
        "dummy_median": DummyRegressor(strategy="median"),
        "depreciation_rule": DepreciationRule(ry),
        "linear": _pipeline(LinearRegression(), NUMERIC_RAW, ry),
        "ridge": _pipeline(_ridge(), NUMERIC_RAW, ry),
        "log_ridge": log_ridge,
        "log_ridge_by_segment": SegmentedRegressor(log_ridge),
        "random_forest": _pipeline(tuned(forest, {"min_samples_leaf": [1, 3, 5]}), NUMERIC_RAW, ry),
        "log_random_forest": log_target(
            _pipeline(tuned(forest, {"min_samples_leaf": [1, 3, 5]}), NUMERIC_RAW, ry)
        ),
        "log_gradient_boosting": log_target(
            _pipeline(
                tuned(boosting, {"max_depth": [2, 3], "learning_rate": [0.05, 0.1]}),
                NUMERIC_RAW,
                ry,
            )
        ),
    }


def with_name_encoding(reference_year: int) -> TransformedTargetRegressor:
    """Ablation: log_ridge plus an out-of-fold target encoding of Car_Name."""
    return log_target(_pipeline(_ridge(), NUMERIC_LOG, reference_year, with_name=True))
