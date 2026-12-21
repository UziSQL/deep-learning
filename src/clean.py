"""Task 2 cleaning steps. All of them are stateless (no statistic is learned from the data),
so they can run on the full dataset before the split without leaking information."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit import row_hashes


def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Drop the given columns (missing ones are ignored)."""
    return df.drop(columns=[c for c in columns if c in df.columns])


def fix_labels(labels: pd.Series) -> pd.Series:
    """'Web Attack \\ufffd XSS' -> 'Web Attack - XSS' (the replacement char stands for a lost en dash)."""
    return labels.str.replace(r"\s*\ufffd\s*", " - ", regex=True)


def remove_exact_duplicates(
    df: pd.DataFrame, features: list[str], label_col: str
) -> tuple[pd.DataFrame, int]:
    """Keep the first copy of every (features + label) row; `day` is ignored. Returns (df, n_removed)."""
    dup = row_hashes(df, features + [label_col]).duplicated(keep="first").to_numpy()
    return df.loc[~dup], int(dup.sum())


def remove_conflicting_groups(
    df: pd.DataFrame, features: list[str], label_col: str
) -> tuple[pd.DataFrame, int, int]:
    """Drop ALL rows of feature vectors that occur with more than one label.

    We cannot know the true label, and keeping one of them would be a guess.
    Returns (df, n_groups, n_rows_removed).
    """
    key = row_hashes(df, features).to_numpy()
    n_labels = df.groupby(key)[label_col].transform("nunique").to_numpy()
    conflict = n_labels > 1
    return df.loc[~conflict], int(pd.unique(key[conflict]).size), int(conflict.sum())


def non_negative_columns(features: list[str], patterns: list[str]) -> list[str]:
    """Columns that cannot be negative by definition (substring match on config patterns)."""
    return [c for c in features if any(p in c for p in patterns)]


def clip_negatives_with_flags(
    df: pd.DataFrame, columns: list[str], suffix: str = "_neg"
) -> tuple[pd.DataFrame, list[str]]:
    """Clip negatives to 0 and add a 0/1 flag for EVERY listed column.

    The flag keeps the information that -1 means 'not observed' (e.g. Init_Win_bytes_*),
    while the clipped value makes log1p safe. A flag is added for every listed column,
    whether or not it has negatives here, so this step never looks at the data to decide
    its output columns; flags that are constant in TRAIN are later removed by the
    train-fitted VarianceThreshold. Returns (df, flag column names).
    """
    df = df.copy()
    flags = []
    for col in columns:
        neg = (df[col] < 0).to_numpy()
        df[col + suffix] = neg.astype(np.float32)
        df.loc[neg, col] = 0.0
        flags.append(col + suffix)
    return df, flags


def inf_to_nan(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, int]:
    """Replace ±Inf by NaN (the imputer inside the train-fitted Pipeline fills them). Returns (df, n_replaced)."""
    values = df[columns].to_numpy()
    inf = np.isinf(values)
    values[inf] = np.nan
    df = df.copy()
    df[columns] = values
    return df, int(inf.sum())
