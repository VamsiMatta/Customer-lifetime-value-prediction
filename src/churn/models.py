"""Baseline model zoo (identical preprocessing, fixed reasonable hyper-parameters)."""
from __future__ import annotations
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from .features import build_preprocessor

MODEL_NAMES = ["LR", "RF", "XGB", "LGBM", "MLP"]


def make_estimator(name: str, seed: int = 0, overrides: dict | None = None):
    est = {
        "LR": LogisticRegression(max_iter=3000, C=1.0, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "XGB": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss", n_jobs=4, random_state=seed, verbosity=0),
        "LGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=4),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=300, random_state=seed),
    }[name]
    return est.set_params(**overrides) if overrides else est


def make_pipeline(name: str, X, seed: int = 0, overrides: dict | None = None) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(X)), ("model", make_estimator(name, seed, overrides))])
