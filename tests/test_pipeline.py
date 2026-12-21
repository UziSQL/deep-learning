"""Unit tests on small synthetic DataFrames (no dataset needed). Run: pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clean import (
    clip_negatives_with_flags,
    fix_labels,
    remove_conflicting_groups,
    remove_exact_duplicates,
)
from src.metrics import best_f1_threshold
from src.models_mlp import MLP
from src.preprocess import build_pipeline
from src.split import overlap_report, stratified_split

FEATURES = ["a", "b"]


def test_dedup_removes_exact_duplicates_and_conflicting_groups():
    df = pd.DataFrame(
        {
            "a": [1, 1, 2, 3, 3, 4],
            "b": [5, 5, 6, 7, 7, 8],
            "label_orig": ["BENIGN", "BENIGN", "DoS", "BENIGN", "DoS", "DoS"],
        }
    ).astype({"a": "float32", "b": "float32"})
    deduped, n_dup = remove_exact_duplicates(df, FEATURES, "label_orig")
    assert n_dup == 1  # row 1 is an exact copy of row 0
    cleaned, n_groups, n_rows = remove_conflicting_groups(deduped, FEATURES, "label_orig")
    assert (n_groups, n_rows) == (1, 2)  # (3, 7) appears as BENIGN and as DoS: both rows go
    assert cleaned.index.tolist() == [0, 2, 5]


def test_split_has_zero_hash_overlap():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": np.arange(1000, dtype="float32"), "b": rng.random(1000).astype("float32")})
    df["y"] = (rng.random(1000) < 0.2).astype(np.int8)
    splits = stratified_split(df, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=42)
    assert sum(len(s) for s in splits.values()) == len(df)
    assert overlap_report(splits, FEATURES)["shared_feature_vectors"].tolist() == [0, 0, 0]
    # stratification keeps the attack share within one percentage point
    shares = [s["y"].mean() for s in splits.values()]
    assert max(shares) - min(shares) < 0.01


def test_pipeline_is_fitted_on_train_only():
    rng = np.random.default_rng(1)
    X_train = pd.DataFrame({"a": rng.random(200) * 10, "b": rng.random(200)})
    X_full = pd.concat([X_train, pd.DataFrame({"a": [1e6] * 50, "b": [5.0] * 50})])
    pipe = build_pipeline().fit(X_train)
    scaler_mean = pipe.named_steps["scale"].mean_
    np.testing.assert_allclose(scaler_mean, np.log1p(X_train).mean().to_numpy(), rtol=1e-6)
    assert not np.allclose(scaler_mean, np.log1p(X_full).mean().to_numpy())


def test_threshold_picks_max_f1_on_toy_example():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.7, 0.4, 0.8, 0.9])
    threshold, f1 = best_f1_threshold(y, scores)
    # brute force over every candidate threshold
    candidates = {t: _f1(y, scores >= t) for t in scores}
    assert threshold == pytest.approx(max(candidates, key=candidates.get))
    assert f1 == pytest.approx(max(candidates.values()))


def _f1(y, pred):
    tp = int((pred & (y == 1)).sum())
    return 2 * tp / (pred.sum() + (y == 1).sum())


def test_mlp_forward_shape():
    model = MLP(in_features=12, hidden=[128, 64], dropout=0.2)
    out = model(torch.randn(32, 12))
    assert out.shape == (32, 1)


def test_label_fix_and_negative_clipping():
    assert fix_labels(pd.Series(["Web Attack \ufffd XSS"])).iloc[0] == "Web Attack - XSS"
    df = pd.DataFrame(
        {
            "Init_Win_bytes_forward": np.array([-1, 5, 0], dtype="float32"),
            "Flow Duration": np.array([3, 4, 5], dtype="float32"),  # no negatives
        }
    )
    out, flags = clip_negatives_with_flags(df, ["Init_Win_bytes_forward", "Flow Duration"])
    # a flag exists for every listed column, independent of the data (no data-driven schema)
    assert flags == ["Init_Win_bytes_forward_neg", "Flow Duration_neg"]
    assert out["Init_Win_bytes_forward"].tolist() == [0, 5, 0]
    assert out["Init_Win_bytes_forward_neg"].tolist() == [1, 0, 0]
    assert out["Flow Duration_neg"].tolist() == [0, 0, 0]
