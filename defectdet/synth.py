"""Procedural product-surface images with labelled defects.

Every image is a 64x64 grayscale patch of one of four surface finishes
(brushed metal, grain, weave, speckle) under random lighting. Defective
patches get one of three defects drawn on top, and a pixel mask of where it is:

- scratch: a thin straight line, brighter or darker than the surface
- spot:    a soft dark blob (dent, contamination)
- crack:   a jagged dark path (random walk)

Everything is numpy; textures are white noise filtered in the Fourier domain.
"""
from __future__ import annotations

import numpy as np

SIZE = 64
CLASSES = ["ok", "scratch", "spot", "crack"]
TEXTURES = ["brushed", "grain", "weave", "speckle"]


def _filtered_noise(rng, n: int, sx: float, sy: float) -> np.ndarray:
    """Gaussian-correlated noise with correlation lengths sx (columns) and sy (rows)."""
    noise = rng.standard_normal((n, SIZE, SIZE))
    k = np.fft.fftfreq(SIZE)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    filt = np.exp(-2 * np.pi ** 2 * ((kx * sx) ** 2 + (ky * sy) ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    out -= out.mean(axis=(1, 2), keepdims=True)
    return out / (out.std(axis=(1, 2), keepdims=True) + 1e-8)


def textures(rng: np.random.Generator, kinds: list[str]) -> np.ndarray:
    """One surface image per entry of `kinds`, values roughly in [0, 1]."""
    n = len(kinds)
    out = np.empty((n, SIZE, SIZE))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for i, kind in enumerate(kinds):
        if kind == "brushed":
            t = _filtered_noise(rng, 1, sx=12.0, sy=0.6)[0]
        elif kind == "grain":
            t = _filtered_noise(rng, 1, sx=1.5, sy=1.5)[0]
        elif kind == "weave":
            period = rng.uniform(5, 8)
            phase = rng.uniform(0, 2 * np.pi, 2)
            t = np.sin(2 * np.pi * xx / period + phase[0]) * np.sin(2 * np.pi * yy / period + phase[1])
            t = t + 0.4 * _filtered_noise(rng, 1, 1.0, 1.0)[0]
        elif kind == "speckle":
            t = (rng.random((SIZE, SIZE)) < 0.04) * 2.5 + 0.5 * _filtered_noise(rng, 1, 2.0, 2.0)[0]
        else:
            raise ValueError(kind)
        t = (t - t.mean()) / (t.std() + 1e-8)
        # lighting: base brightness, texture contrast and a soft gradient
        base = rng.uniform(0.35, 0.65)
        contrast = rng.uniform(0.05, 0.09)
        gx, gy = rng.uniform(-0.1, 0.1, 2)
        out[i] = base + contrast * t + gx * (xx / SIZE - 0.5) + gy * (yy / SIZE - 0.5)
    return out


def _segment_distance(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def draw_defect(rng: np.random.Generator, kind: str, strength: float = 1.0):
    """Return (delta image, mask) for one defect of the given kind."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    delta = np.zeros((SIZE, SIZE))
    if kind == "scratch":
        cx, cy = rng.uniform(12, SIZE - 12, 2)
        angle = rng.uniform(0, np.pi)
        half = rng.uniform(8, 20)
        x0, y0 = cx - half * np.cos(angle), cy - half * np.sin(angle)
        x1, y1 = cx + half * np.cos(angle), cy + half * np.sin(angle)
        d = _segment_distance(xx, yy, x0, y0, x1, y1)
        sign = rng.choice([-1.0, 1.0])
        delta = sign * rng.uniform(0.10, 0.20) * np.exp(-(d / 0.7) ** 2)
    elif kind == "spot":
        cx, cy = rng.uniform(8, SIZE - 8, 2)
        r = rng.uniform(2.0, 4.5)
        delta = -rng.uniform(0.10, 0.20) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    elif kind == "crack":
        x, y = rng.uniform(16, SIZE - 16, 2)
        heading = rng.uniform(0, 2 * np.pi)
        d = np.full((SIZE, SIZE), np.inf)
        for _ in range(int(rng.integers(6, 12))):
            heading += rng.normal(0, 0.7)
            step = rng.uniform(2, 4)
            nx = np.clip(x + step * np.cos(heading), 1, SIZE - 2)
            ny = np.clip(y + step * np.sin(heading), 1, SIZE - 2)
            d = np.minimum(d, _segment_distance(xx, yy, x, y, nx, ny))
            x, y = nx, ny
        delta = -rng.uniform(0.12, 0.22) * np.exp(-(d / 0.6) ** 2)
    elif kind != "ok":
        raise ValueError(kind)
    delta *= strength
    mask = np.abs(delta) > 0.25 * np.abs(delta).max() if kind != "ok" else np.zeros((SIZE, SIZE), bool)
    return delta, mask


def generate(n: int = 2000, seed: int = 0, class_probs=(0.55, 0.15, 0.15, 0.15),
             noise: float = 0.02, defect_strength: float = 1.4):
    """Return images (n, 64, 64) float32 in [0, 1], labels, texture ids and defect masks.

    defect_strength scales defect contrast. At 1.0 the small CNN needed about
    30 epochs (2 minutes on CPU) to pass 0.75 macro F1; 1.4 keeps defects
    subtle on the busier textures but trains in about a minute.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(CLASSES), size=n, p=class_probs)
    tex = rng.integers(len(TEXTURES), size=n)
    images = textures(rng, [TEXTURES[t] for t in tex])
    masks = np.zeros((n, SIZE, SIZE), dtype=bool)
    for i, lab in enumerate(labels):
        delta, mask = draw_defect(rng, CLASSES[lab], defect_strength)
        images[i] += delta
        masks[i] = mask
    images += rng.normal(0, noise, images.shape)
    return (np.clip(images, 0, 1).astype(np.float32), labels.astype(np.int64),
            tex.astype(np.int64), masks)
