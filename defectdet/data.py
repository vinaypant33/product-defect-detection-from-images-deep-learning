"""Splits, tensors and augmentation."""
from __future__ import annotations

import numpy as np
import torch


def stratified_split(labels: np.ndarray, val: float = 0.15, test: float = 0.15, seed: int = 0):
    """Index arrays (train, val, test) with the class mix kept in each part."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_test, n_val = int(round(len(idx) * test)), int(round(len(idx) * val))
        parts[2].append(idx[:n_test])
        parts[1].append(idx[n_test:n_test + n_val])
        parts[0].append(idx[n_test + n_val:])
    return tuple(np.sort(np.concatenate(p)) for p in parts)


def subsample_per_class(labels: np.ndarray, idx: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """Keep at most `per_class` examples of each class from idx (a small labelled budget)."""
    rng = np.random.default_rng(seed)
    keep = [rng.permutation(idx[labels[idx] == c])[:per_class] for c in np.unique(labels[idx])]
    return np.sort(np.concatenate(keep))


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(n, H, W) floats in [0, 1] -> (n, 1, H, W), standardized per image.

    Per-image standardization removes the lighting differences between
    patches, so the network looks at local contrast instead of brightness.
    """
    x = torch.as_tensor(images, dtype=torch.float32).unsqueeze(1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-3)
    return (x - mean) / std


def augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random flips and 90-degree rotations: a defect is a defect in any orientation."""
    out = x.clone()
    n = len(out)
    r = torch.rand(n, 3, generator=generator)
    flip_h, flip_v = r[:, 0] < 0.5, r[:, 1] < 0.5
    out[flip_h] = out[flip_h].flip(-1)
    out[flip_v] = out[flip_v].flip(-2)
    rot = r[:, 2] < 0.5
    out[rot] = out[rot].transpose(-1, -2)
    return out
