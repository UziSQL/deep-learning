"""Load the 8 CIC-IDS2017 MachineLearningCSV files into one DataFrame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
META_COLUMNS = ["Label", "label_orig", "y", "day"]


def find_csvs(raw_dir: Path) -> list[Path]:
    """All CSVs below raw_dir (recursive: the folder name inside the zip varies), in weekday order."""
    files = list(Path(raw_dir).rglob("*.csv"))
    if len(files) != 8:
        raise FileNotFoundError(f"Expected 8 CSVs below {raw_dir}, found {len(files)}")
    return sorted(files, key=_day_sort_key)


def day_name(path: Path) -> str:
    """'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv' -> 'Friday-Afternoon-DDos'."""
    stem = path.name.replace(".pcap_ISCX.csv", "")
    return stem.replace("-WorkingHours", "").replace("-workingHours", "")


def _day_sort_key(path: Path) -> tuple[int, int, str]:
    """Weekday first, then Morning before Afternoon."""
    name = day_name(path)
    weekday = next(i for i, d in enumerate(DAY_ORDER) if name.startswith(d))
    return weekday, 0 if "Morning" in name else 1, name


def load_day(path: Path, label_col: str = "Label") -> pd.DataFrame:
    """Read one CSV: strip column names, cast features to float32, add `day`.

    The broken en dash in the web attack labels is stored as U+FFFD; reading as UTF-8
    with errors='replace' keeps it visible so the audit can count it.
    """
    df = pd.read_csv(path, skipinitialspace=True, encoding="utf-8", encoding_errors="replace")
    df.columns = df.columns.str.strip()
    features = [c for c in df.columns if c != label_col]
    # 'Infinity' strings are parsed by pandas as +inf; to_numeric guards against stray text.
    df[features] = df[features].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    df[label_col] = df[label_col].astype(str).str.strip()
    df["day"] = day_name(path)
    return df


def load_all(raw_dir: Path, label_col: str = "Label") -> pd.DataFrame:
    """Concatenate all 8 days; index 0..N-1 is the 'original row index' used in the manifest."""
    frames = [load_day(p, label_col) for p in find_csvs(raw_dir)]
    df = pd.concat(frames, ignore_index=True)
    order = [day_name(p) for p in find_csvs(raw_dir)]
    df["day"] = pd.Categorical(df["day"], categories=order, ordered=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column except label / metadata columns."""
    return [c for c in df.columns if c not in META_COLUMNS]


def add_targets(df: pd.DataFrame, benign: str = "BENIGN", label_col: str = "Label") -> pd.DataFrame:
    """Rename the raw label to `label_orig` and add the binary target `y` (BENIGN=0, attack=1)."""
    df = df.rename(columns={label_col: "label_orig"})
    df["y"] = (df["label_orig"] != benign).astype(np.int8)
    return df
