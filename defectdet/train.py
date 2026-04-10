"""Training loop with class weighting, augmentation and early stopping."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from .data import augment


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i:i + batch]).softmax(1) for i in range(0, len(x), batch)]).numpy()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        denom = np.sum(y_pred == c) + np.sum(y_true == c)
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def fit(model: nn.Module, x_tr: torch.Tensor, y_tr: np.ndarray, x_va: torch.Tensor, y_va: np.ndarray,
        epochs: int = 20, lr: float = 3e-3, batch_size: int = 64, patience: int = 6,
        seed: int = 0, trainable=None, verbose: bool = False) -> list[dict]:
    """Train in place, keep the weights with the best validation macro F1.

    `trainable` limits the optimizer to some parameters (for fine-tuning with a
    frozen backbone). Classes are weighted by inverse frequency so the rare
    defect types count as much as the many good parts.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n_classes = int(max(y_tr.max(), y_va.max())) + 1
    counts = np.bincount(y_tr, minlength=n_classes).astype(float)
    weights = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    params = list(trainable) if trainable is not None else list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y_tr_t = torch.as_tensor(y_tr)

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(len(x_tr), generator=gen)
        total = 0.0
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            loss = loss_fn(model(augment(x_tr[b], gen)), y_tr_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        val_f1 = macro_f1(y_va, predict_proba(model, x_va).argmax(1), n_classes)
        history.append({"epoch": epoch, "loss": total / len(x_tr), "val_macro_f1": val_f1,
                        "seconds": time.perf_counter() - t0})
        if verbose:
            print(f"  epoch {epoch:>2}  loss {history[-1]['loss']:.3f}  val F1 {val_f1:.3f}"
                  f"  {history[-1]['seconds']:.1f}s")
        if val_f1 > best:
            best, best_state, bad = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return history
