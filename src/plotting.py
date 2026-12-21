"""One shared figure style and a save helper, so every figure in the report looks the same."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.utils import path_from_config, rel_path

STYLE = {
    "figure.figsize": (9, 4.8),
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


def set_style() -> None:
    """Apply the shared matplotlib style (call once per notebook)."""
    plt.rcParams.update(STYLE)


def bar_chart(
    data: "pd.Series | pd.DataFrame", title: str, xlabel: str, ylabel: str, log: bool = True
) -> plt.Figure:
    """Vertical bar chart (grouped if `data` is a DataFrame), optional log y-axis, with value labels."""
    fig, ax = plt.subplots()
    data.plot.bar(ax=ax, logy=log, width=0.8)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", fontsize=7, rotation=90, padding=2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if log:
        ax.set_ylim(top=ax.get_ylim()[1] * 20)  # headroom for the rotated value labels
    ax.tick_params(axis="x", labelrotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    return fig


def training_curves(history: pd.DataFrame, title: str, best_epoch: int | None = None) -> plt.Figure:
    """Left: train/val loss per epoch. Right: validation PR-AUC per epoch (best epoch marked)."""
    fig, (ax_loss, ax_ap) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_loss.plot(history["epoch"], history["train_loss"], marker="o", label="train loss")
    ax_loss.plot(history["epoch"], history["val_loss"], marker="o", label="validation loss")
    ax_loss.set(title="Weighted BCE loss", xlabel="Epoch", ylabel="Loss (BCE with pos_weight)")
    ax_loss.legend()
    ax_ap.plot(history["epoch"], history["val_pr_auc"], marker="o", color="tab:green")
    if best_epoch is not None:
        ax_ap.axvline(best_epoch, ls="--", color="grey", label=f"best epoch = {best_epoch}")
        ax_ap.legend()
    ax_ap.set(title="Validation PR-AUC", xlabel="Epoch", ylabel="PR-AUC (average precision)")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def save_fig(fig: plt.Figure, cfg: dict[str, Any], name: str) -> str:
    """Save to results/figures/<name>.png at 150 dpi; returns the repo-relative path.

    The figure is still shown inline. In notebooks write `_ = save_fig(...)` so the
    returned path is not echoed as the cell output.
    """
    out = path_from_config(cfg, "figures") / f"{name}.png"
    fig.savefig(out)
    print(f"Saved figure -> {rel_path(out)}")
    return rel_path(out)
