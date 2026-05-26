"""Self-supervised pretraining of the backbone, then fine-tuning on few labels.

No pretrained ImageNet weights can be downloaded here, so transfer learning is
done the way industrial inspection often does it when labelled defects are
scarce: pretrain on a pretext task that needs no defect labels, then keep the
backbone and train a new head on the small labelled set.

Pretext task (CutPaste, Li et al. 2021, simplified): on defect-free surfaces,
cut a small rectangle, jitter its brightness and paste it somewhere else. The
network learns to tell surface finish (4 textures) x pasted-or-not (2), which
forces it to learn texture statistics and local irregularities, both useful
for spotting defects.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import stratified_split, to_tensor
from .model import Backbone, DefectNet
from .synth import SIZE, TEXTURES, generate
from .train import fit


def cutpaste(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = int(rng.integers(3, 16)), int(rng.integers(3, 16))
    if rng.random() < 0.5:  # long thin patches look like scratches
        h, w = int(rng.integers(1, 3)), int(rng.integers(10, 24))
    y0, x0 = rng.integers(0, SIZE - h), rng.integers(0, SIZE - w)
    patch = img[y0:y0 + h, x0:x0 + w] * rng.uniform(0.75, 1.25)
    if rng.random() < 0.5:
        patch, (h, w) = patch.T, (w, h)
    y1, x1 = rng.integers(0, SIZE - h), rng.integers(0, SIZE - w)
    out[y1:y1 + h, x1:x1 + w] = patch
    return np.clip(out, 0, 1)


def pretext_dataset(n: int = 3000, seed: int = 100):
    """Defect-free images, half of them cut-pasted. Label = texture * 2 + pasted."""
    rng = np.random.default_rng(seed)
    images, _, tex, _ = generate(n=n, seed=seed, class_probs=(1.0, 0.0, 0.0, 0.0))
    pasted = rng.random(n) < 0.5
    for i in np.flatnonzero(pasted):
        images[i] = cutpaste(images[i], rng)
    return images, (tex * 2 + pasted).astype(np.int64)


def pretrain_backbone(n: int = 3000, epochs: int = 8, seed: int = 100, verbose: bool = False):
    images, labels = pretext_dataset(n, seed)
    tr, va, _ = stratified_split(labels, val=0.15, test=0.0, seed=seed)
    x = to_tensor(images)
    net = DefectNet(n_classes=2 * len(TEXTURES))
    history = fit(net, x[tr], labels[tr], x[va], labels[va], epochs=epochs, patience=epochs, seed=seed,
                  verbose=verbose)
    return net.backbone, history


def finetune_model(backbone: Backbone, n_classes: int = 4, freeze_blocks: int = 1) -> tuple[DefectNet, list]:
    """New head on a copy of a pretrained backbone; the first `freeze_blocks` conv blocks stay fixed."""
    bb = Backbone()
    bb.load_state_dict(backbone.state_dict())
    for block in list(bb.blocks)[:freeze_blocks]:
        for p in block.parameters():
            p.requires_grad = False
    net = DefectNet(n_classes=n_classes, backbone=bb)
    return net, [p for p in net.parameters() if p.requires_grad]


def save_backbone(backbone: Backbone, path) -> None:
    torch.save(backbone.state_dict(), path)


def load_backbone(path) -> Backbone:
    bb = Backbone()
    bb.load_state_dict(torch.load(path, weights_only=True))
    return bb
