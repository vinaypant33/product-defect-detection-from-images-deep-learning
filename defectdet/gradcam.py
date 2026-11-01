"""Grad-CAM heatmaps: where in the patch the network saw the defect.

The classifier is never told where defects are, but the generator knows
(pixel masks), so the heatmaps can be checked: `pointing_game` counts how often
the hottest heatmap cell falls on the defect.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import DefectNet


def gradcam(model: DefectNet, x: torch.Tensor, target: torch.Tensor | None = None) -> np.ndarray:
    """Heatmaps (n, H, W) in [0, 1] for class `target` (default: the predicted class)."""
    model.eval()
    fmap = model.backbone.feature_map(x)
    fmap.retain_grad()
    pooled = torch.cat([fmap.mean(dim=(2, 3)), fmap.amax(dim=(2, 3))], dim=1)
    logits = model.head(pooled)
    if target is None:
        target = logits.argmax(1)
    logits.gather(1, target[:, None]).sum().backward()
    weights = fmap.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam.detach()
    peak = cam.flatten(1).amax(1).clamp(min=1e-8)[:, None, None]
    return (cam / peak).numpy()


def pointing_game(cams: np.ndarray, masks: np.ndarray, tolerance: int = 3) -> float:
    """Share of images whose heatmap peak lies within `tolerance` pixels of the defect mask."""
    hits = 0
    for cam, mask in zip(cams, masks):
        r, c = np.unravel_index(cam.argmax(), cam.shape)
        window = mask[max(0, r - tolerance):r + tolerance + 1, max(0, c - tolerance):c + tolerance + 1]
        hits += bool(window.any())
    return hits / max(len(cams), 1)


def random_baseline(masks: np.ndarray, tolerance: int = 3, seed: int = 0) -> float:
    """Pointing-game score of a heatmap peak placed uniformly at random."""
    rng = np.random.default_rng(seed)
    cams = rng.random(masks.shape)
    return pointing_game(cams, masks, tolerance)
