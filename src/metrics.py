"""Metrics, threshold selection and inference timing shared by all models."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """PR-AUC as average precision (step-wise area, no optimistic interpolation)."""
    return float(average_precision_score(y_true, scores))


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Threshold with maximum F1 on the PR curve. Call it on VALIDATION data only.

    precision_recall_curve returns one more (precision, recall) point than thresholds;
    the last point (recall=0) has no threshold and is dropped.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """PR-AUC, ROC-AUC (threshold-free) and F1/precision/recall/FPR at `threshold` (score >= threshold = attack)."""
    y_pred = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pr_auc": pr_auc(y_true, scores),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / len(y_true),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def subset_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float, masks: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Rows, attacks, recall, FPR, FP and FN at a fixed threshold, for each named subset of rows."""
    y_pred = scores >= threshold
    rows = []
    for name, mask in masks.items():
        y, p = y_true[mask], y_pred[mask]
        pos, neg = int(y.sum()), int((y == 0).sum())
        rows.append(
            {
                "subset": name,
                "rows": int(mask.sum()),
                "attacks": pos,
                "recall": float((p & (y == 1)).sum() / pos) if pos else np.nan,
                "fpr": float((p & (y == 0)).sum() / neg) if neg else np.nan,
                "fp": int((p & (y == 0)).sum()),
                "fn": int((~p & (y == 1)).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("subset")


def recall_per_label(labels: pd.Series, y_pred: np.ndarray, few_sample: list[str]) -> pd.DataFrame:
    """Detected / total per original label. BENIGN 'recall' is the share correctly NOT flagged."""
    df = pd.DataFrame({"label": labels.to_numpy(), "flagged": y_pred})
    table = df.groupby("label")["flagged"].agg(total="size", detected="sum")
    benign = table.index == "BENIGN"
    table.loc[benign, "detected"] = table.loc[benign, "total"] - table.loc[benign, "detected"]
    table["recall"] = table["detected"] / table["total"]
    table["detected / total"] = [f"{d:,} / {t:,}" for d, t in zip(table["detected"], table["total"])]
    table["note"] = ["too few samples: counts only" if lab in few_sample else "" for lab in table.index]
    table.loc[table["note"] != "", "recall"] = np.nan  # a rate on a handful of rows is not meaningful
    return table.sort_values("total", ascending=False)


def time_inference(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, repeats: int) -> float:
    """Median wall-clock seconds of `predict(X)` over `repeats` runs (one warm-up run first)."""
    predict(X)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(X)
        times.append(time.perf_counter() - start)
    return float(np.median(times))
