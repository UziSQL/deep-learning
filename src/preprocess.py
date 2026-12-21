"""Learned preprocessing as ONE sklearn Pipeline, so it can only be fitted on train."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def build_pipeline() -> Pipeline:
    """Imputer -> log1p -> VarianceThreshold -> StandardScaler.

    - SimpleImputer(median): fills NaN (former ±Inf / 0÷0) with the TRAIN median; robust to outliers.
    - log1p: flow features span many orders of magnitude (bytes/s up to 1e9); log compresses
      them so the MLP and LogReg see comparable scales. Safe because negatives were clipped to 0.
    - VarianceThreshold(0): removes columns that are constant IN TRAIN.
    - StandardScaler: zero mean / unit variance with TRAIN statistics; helps gradient descent.
    """
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scale", StandardScaler()),
        ]
    )


def build_naive_pipeline() -> Pipeline:
    """The LEAKY reference for Task 6: imputer + scaler, meant to be fitted on ALL data."""
    return Pipeline(steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])


def transform_float32(pipe: Pipeline, X) -> np.ndarray:
    """Apply a fitted pipeline and return a float32 array (half the memory of float64)."""
    return pipe.transform(X).astype(np.float32, copy=False)
