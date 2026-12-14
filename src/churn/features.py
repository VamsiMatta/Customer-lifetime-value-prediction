"""Preprocessing shared by all models (fit inside CV folds -> no leakage)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    is_num = lambda c: pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
    cat = [c for c in X.columns if not is_num(c)]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False))]), cat),
    ], verbose_feature_names_out=True)


def raw_feature_of(transformed_name: str, raw_cols: list[str]) -> str:
    """Map 'cat__oh__Contract_Month-to-month' / 'num__sc__tenure' back to the raw column."""
    s = transformed_name.split("__", 1)[-1]
    s = s.split("__", 1)[-1] if "__" in s else s
    for c in sorted(raw_cols, key=len, reverse=True):
        if s == c or s.startswith(c + "_"):
            return c
    return s
