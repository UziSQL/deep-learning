"""Task 1 audit: functions that DESCRIBE data quality issues and return DataFrames.

Nothing here removes rows or columns, and nothing selects features using the label.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def row_hashes(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """64-bit hash per row over `columns` (index ignored). Faster than df.duplicated on 80 cols."""
    return pd.util.hash_pandas_object(df[columns], index=False)


def overview(df: pd.DataFrame, features: list[str], label_col: str) -> pd.DataFrame:
    """Rows and feature count per day, plus a total row."""
    per_day = df.groupby("day", observed=True).size().rename("rows").to_frame()
    per_day["attacks"] = df[df[label_col] != "BENIGN"].groupby("day", observed=True).size()
    per_day.loc["TOTAL"] = per_day.sum()
    per_day["n_features"] = len(features)
    return per_day.fillna(0).astype(int)


def label_distribution(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Rows per label (rows) and day (columns), with totals."""
    table = pd.crosstab(df[label_col], df["day"], margins=True, margins_name="TOTAL")
    return table.sort_values("TOTAL", ascending=False)


def exact_duplicates(df: pd.DataFrame, features: list[str], label_col: str) -> pd.Series:
    """Boolean mask: row is an extra copy (features + label equal to an earlier row; `day` ignored)."""
    return row_hashes(df, features + [label_col]).duplicated(keep="first")


def conflicting_groups(df: pd.DataFrame, features: list[str], label_col: str) -> pd.DataFrame:
    """Rows whose feature vector appears with more than one label.

    Returns one row per affected flow with its group hash, so callers can count groups
    (n unique hashes), rows, and break them down per label / day.
    """
    key = row_hashes(df, features)
    n_labels = df.groupby(key.values)[label_col].transform("nunique")
    mask = (n_labels > 1).to_numpy()
    out = df.loc[mask, [label_col, "day"]].copy()
    out["group_hash"] = key[mask].to_numpy()
    out["binary_conflict"] = out.groupby("group_hash")[label_col].transform(
        lambda s: (s == "BENIGN").any() and (s != "BENIGN").any()
    )
    return out


def nan_inf_per_column(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """NaN, +Inf and -Inf counts for every column that has at least one."""
    values = df[features]
    table = pd.DataFrame(
        {
            "nan": values.isna().sum(),
            "pos_inf": np.isposinf(values).sum(),
            "neg_inf": np.isneginf(values).sum(),
        }
    )
    return table[table.sum(axis=1) > 0]


def count_by_day(df: pd.DataFrame, mask: pd.Series | np.ndarray, name: str) -> pd.Series:
    """How many rows in `mask` fall on each day."""
    return (
        df.loc[np.asarray(mask), "day"]
        .value_counts()
        .reindex(df["day"].cat.categories, fill_value=0)
        .rename(name)
    )


def count_by_label(df: pd.DataFrame, mask: pd.Series | np.ndarray, label_col: str, name: str) -> pd.Series:
    """How many rows in `mask` carry each label (labels with zero rows are omitted)."""
    counts = df.loc[np.asarray(mask), label_col].value_counts().rename(name)
    return counts[counts > 0]


def issue_breakdown(df: pd.DataFrame, masks: dict[str, np.ndarray], by: str) -> pd.DataFrame:
    """Rows affected by each issue (columns), grouped by `by` ('day' or the label column), with totals."""
    keys = df[by].reset_index(drop=True)  # keeps the categorical weekday order for `day`
    table = pd.DataFrame(
        {name: pd.Series(np.asarray(m)).groupby(keys, observed=True).sum() for name, m in masks.items()}
    )
    table.loc["TOTAL"] = table.sum()
    return table.astype(int)


def negative_values(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per column with negatives: rows affected, share of all rows, most frequent negative value.

    `mode_share_of_negatives` tells whether the negatives are one repeated code (a sentinel
    such as -1, share close to 1) or spread over many values (noise / glitches).
    """
    rows = []
    for col in features:
        negatives = df.loc[df[col] < 0, col]
        if negatives.empty:
            continue
        counts = negatives.value_counts()
        rows.append(
            {
                "column": col,
                "rows_with_negative": len(negatives),
                "share_of_all_rows": len(negatives) / len(df),
                "most_frequent_negative": float(counts.index[0]),
                "mode_share_of_negatives": counts.iloc[0] / len(negatives),
                "min_value": float(negatives.min()),
            }
        )
    table = pd.DataFrame(rows).set_index("column")
    return table.sort_values("rows_with_negative", ascending=False)


def constant_columns(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Columns with a single unique value (NaN counted as a value) over the whole data."""
    return [c for c in features if df[c].nunique(dropna=False) <= 1]


def identical_column_groups(df: pd.DataFrame, features: list[str]) -> list[list[str]]:
    """Groups of columns whose full value vectors are identical (compared via MD5 of value hashes)."""
    digests: dict[str, list[str]] = {}
    for col in features:
        values = pd.util.hash_pandas_object(df[col], index=False).to_numpy()
        digests.setdefault(hashlib.md5(values.tobytes()).hexdigest(), []).append(col)
    return [cols for cols in digests.values() if len(cols) > 1]


def constant_and_identical(constant_cols: list[str], identical_groups: list[list[str]]) -> list[str]:
    """Constant columns that also belong to an identical-column group (counted in both findings)."""
    in_groups = {c for group in identical_groups for c in group}
    return [c for c in constant_cols if c in in_groups]


def broken_labels(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Labels containing non-ASCII characters (e.g. the lost en dash in web attack labels)."""
    counts = df[label_col].value_counts()
    broken = counts[[not lab.isascii() for lab in counts.index]]
    return pd.DataFrame({"label_repr": [repr(lab) for lab in broken.index], "rows": broken.to_numpy()})
