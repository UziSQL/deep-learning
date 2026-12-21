"""Task 3 baselines: model factories and a validation-set grid search."""

from __future__ import annotations

import itertools
import time
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.metrics import pr_auc


def make_logreg(C: float, max_iter: int, seed: int) -> LogisticRegression:
    """L2 logistic regression; class_weight='balanced' compensates the benign majority."""
    return LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter, random_state=seed)


def make_hgb(
    learning_rate: float, max_leaf_nodes: int, max_iter: int, seed: int
) -> HistGradientBoostingClassifier:
    """Gradient-boosted trees on histograms; early_stopping=False so no internal split of OUR train data."""
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )


def fit_timed(model: ClassifierMixin, X: np.ndarray, y: np.ndarray) -> tuple[ClassifierMixin, float, bool]:
    """Fit and return (model, seconds, converged). Convergence warnings are recorded, not hidden."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        model.fit(X, y)
        seconds = time.perf_counter() - start
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, seconds, converged


def grid_search_val(
    factory: Callable[..., ClassifierMixin],
    grid: dict[str, list[Any]],
    fixed: dict[str, Any],
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> pd.DataFrame:
    """Fit every grid point on (X_fit, y_fit) and score PR-AUC on the VALIDATION set."""
    X_fit, y_fit, X_val, y_val = data
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        model, seconds, converged = fit_timed(factory(**params, **fixed), X_fit, y_fit)
        score = pr_auc(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({**params, "val_pr_auc": score, "fit_time_s": seconds, "converged": converged})
        print(f"{params} -> val PR-AUC {score:.5f} ({seconds:.1f} s)")
    return pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False, ignore_index=True)
