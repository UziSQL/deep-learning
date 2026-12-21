"""MLP for binary intrusion detection and its own training loop with early stopping."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.metrics import pr_auc


class MLP(nn.Module):
    """[Linear -> ReLU -> Dropout] per hidden layer, then Linear(1) that outputs a logit.

    No sigmoid at the end: BCEWithLogitsLoss applies it internally in a numerically
    stable way, and the logit is monotone in the probability, so ranking metrics agree.
    """

    def __init__(self, in_features: int, hidden: list[int] = (128, 64), dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = in_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_scores(model: nn.Module, X: np.ndarray | torch.Tensor, batch_size: int = 65536) -> np.ndarray:
    """Attack probability for every row (eval mode: dropout off)."""
    model.eval()
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(np.require(X, np.float32, ["C", "W"]))
    logits = [model(X[i : i + batch_size]) for i in range(0, len(X), batch_size)]
    return torch.sigmoid(torch.cat(logits)).squeeze(1).numpy()


def make_loss(y_train: np.ndarray) -> nn.BCEWithLogitsLoss:
    """Weighted BCE with pos_weight = n_neg / n_pos computed on TRAIN.

    Why pos_weight and not a weighted sampler: the loss weight uses every benign row in
    every epoch (a sampler would show some benign rows rarely and repeat rare attacks many
    times), keeps the epoch definition simple, and needs no extra randomness.
    """
    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))


def _train_one_epoch(model, X, y, loss_fn, optimizer, batch_size: int, gen: torch.Generator) -> float:
    """One pass over shuffled mini-batches; returns the mean training loss."""
    model.train()
    order = torch.randperm(len(X), generator=gen)
    total = 0.0
    for start in range(0, len(X), batch_size):
        idx = order[start : start + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    return total / len(X)


@torch.no_grad()
def _validate(model, X, y, loss_fn) -> tuple[float, float]:
    """Validation loss and PR-AUC."""
    model.eval()
    logits = torch.cat([model(X[i : i + 65536]) for i in range(0, len(X), 65536)])
    return loss_fn(logits, y).item(), pr_auc(y.numpy().ravel(), logits.numpy().ravel())


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[MLP, pd.DataFrame, dict[str, float]]:
    """Train with Adam and early stopping on validation PR-AUC; return the BEST model, history, info."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    # Arrays read from parquet are read-only and torch warns on non-writable arrays:
    # np.require copies X only if needed; np.array always copies the (small) label vectors.
    Xt = torch.from_numpy(np.require(X_train, np.float32, ["C", "W"]))
    Xv = torch.from_numpy(np.require(X_val, np.float32, ["C", "W"]))
    yt = torch.from_numpy(np.array(y_train, dtype=np.float32)).unsqueeze(1)
    yv = torch.from_numpy(np.array(y_val, dtype=np.float32)).unsqueeze(1)
    model = MLP(Xt.shape[1], cfg["hidden"], cfg["dropout"])
    loss_fn = make_loss(y_train)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    start = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = _train_one_epoch(model, Xt, yt, loss_fn, optimizer, cfg["batch_size"], gen)
        val_loss, val_ap = _validate(model, Xv, yv, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_pr_auc": val_ap,
                "epoch_s": time.perf_counter() - t0,
            }
        )
        improved = val_ap > best_ap
        if improved:
            best_ap, best_state, best_epoch, wait = val_ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
        print(
            f"seed {seed} | epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val PR-AUC {val_ap:.5f} | {history[-1]['epoch_s']:.1f} s{' *' if improved else ''}"
        )
        if wait >= cfg["patience"]:
            print(f"early stop: no val PR-AUC gain for {cfg['patience']} epochs")
            break
    model.load_state_dict(best_state)
    info = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_pr_auc": best_ap,
        "train_time_s": time.perf_counter() - start,
        "n_params": count_parameters(model),
    }
    return model, pd.DataFrame(history), info
