"""Stratified 70/15/15 split, hash-based overlap proof and split manifest."""

from __future__ import annotations

from itertools import combinations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.audit import row_hashes


def stratified_split(
    df: pd.DataFrame, ratios: dict[str, float], seed: int, stratify_col: str = "y"
) -> dict[str, pd.DataFrame]:
    """Split into train/val/test with the class ratio preserved in every part.

    Two calls of train_test_split: train vs rest, then rest into val and test.
    """
    rest_size = ratios["val"] + ratios["test"]
    train, rest = train_test_split(df, test_size=rest_size, stratify=df[stratify_col], random_state=seed)
    test_share = ratios["test"] / rest_size
    val, test = train_test_split(rest, test_size=test_share, stratify=rest[stratify_col], random_state=seed)
    return {"train": train, "val": val, "test": test}


def overlap_report(splits: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    """Number of identical feature vectors shared by each pair of splits (must be 0)."""
    hashes = {name: set(row_hashes(part, features).to_numpy()) for name, part in splits.items()}
    rows = [
        {"pair": f"{a}-{b}", "shared_feature_vectors": len(hashes[a] & hashes[b])}
        for a, b in combinations(splits, 2)
    ]
    return pd.DataFrame(rows)


def copies_in_train(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> int:
    """Number of test rows whose values in `columns` exactly match some train row."""
    train_hashes = set(row_hashes(train, columns).to_numpy())
    return int(pd.Series(row_hashes(test, columns).to_numpy()).isin(train_hashes).sum())


def build_manifest(splits: dict[str, pd.DataFrame], features: list[str]) -> pd.DataFrame:
    """One row per kept flow: original row index (in the raw concatenation), row hash, split."""
    parts = [
        pd.DataFrame(
            {"orig_index": part.index, "row_hash": row_hashes(part, features).to_numpy(), "split": name}
        )
        for name, part in splits.items()
    ]
    return pd.concat(parts, ignore_index=True).sort_values("orig_index", ignore_index=True)


def split_label_counts(splits: dict[str, pd.DataFrame], col: str) -> pd.DataFrame:
    """Counts of `col` (rows) per split (columns); labels absent from a split show 0."""
    return (
        pd.DataFrame({name: part[col].value_counts() for name, part in splits.items()}).fillna(0).astype(int)
    )
