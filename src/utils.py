"""Reproducibility helpers: config loading, seeding, timing and environment logging."""

from __future__ import annotations

import os
import platform
import random
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml

# Repository root = parent of src/. Notebooks run from notebooks/, so all paths
# are resolved against this root instead of the current working directory.
ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict[str, Any]:
    """Read config.yaml and return it as a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path_from_config(cfg: dict[str, Any], key: str) -> Path:
    """Absolute path for cfg['paths'][key]; creates parent folders for outputs."""
    p = ROOT / cfg["paths"][key]
    (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def rel_path(path: str | Path) -> str:
    """Path relative to the repository root with forward slashes, e.g. 'results/tables/x.csv'.

    Used in every printed path so that no absolute local path (user folder) ends up in outputs.
    """
    return Path(path).resolve().relative_to(ROOT).as_posix()


def set_seed(seed: int) -> None:
    """Seed Python `random`, NumPy and PyTorch (scikit-learn uses explicit random_state)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch is not needed in every notebook
        pass
    print(f"Seeds set: python random / numpy / torch = {seed}; sklearn random_state = {seed}")


def quiet_warnings() -> None:
    """Silence known harmless warnings so notebook outputs stay readable."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*use_deterministic_algorithms.*")
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 160)


def _cpu_name() -> str:
    """Best-effort human-readable CPU model name."""
    if sys.platform == "win32":
        import subprocess

        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def env_info() -> pd.DataFrame:
    """Versions of the main libraries plus CPU, RAM and OS, as a one-column table."""
    import psutil
    import sklearn

    info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": _cpu_name(),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch"] = "not installed"
    return pd.DataFrame.from_dict(info, orient="index", columns=["value"])


@contextmanager
def timer(name: str, store: dict[str, float] | None = None) -> Iterator[None]:
    """Context manager that prints (and optionally stores) wall-clock seconds."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if store is not None:
        store[name] = elapsed
    print(f"[time] {name}: {elapsed:,.1f} s")


def save_table(df: pd.DataFrame, cfg: dict[str, Any], name: str, index: bool = False) -> str:
    """Save a small result table as CSV to results/tables/<name>.csv; returns the repo-relative path."""
    out = path_from_config(cfg, "tables") / f"{name}.csv"
    df.to_csv(out, index=index)
    print(f"Saved table -> {rel_path(out)}")
    return rel_path(out)
