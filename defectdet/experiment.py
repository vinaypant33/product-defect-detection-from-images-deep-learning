"""Label-budget experiment: training from scratch vs fine-tuning a pretrained backbone.

For each budget (labelled images per class) and seed, the same small training
set is used to train a fresh network and to fine-tune the CutPaste-pretrained
backbone. Both are scored on the same test split.
"""
from __future__ import annotations

import time

import pandas as pd

from .data import stratified_split, subsample_per_class, to_tensor
from .evaluate import evaluate
from .model import DefectNet
from .pretrain import finetune_model, pretrain_backbone
from .synth import generate
from .train import fit, predict_proba


def run(budgets=(10, 25, 50, 100), seeds=(0, 1, 2), freeze_blocks: int = 1, n_images: int = 2000):
    t0 = time.perf_counter()
    backbone, pre_hist = pretrain_backbone()
    pretrain_s = time.perf_counter() - t0
    images, labels, _, _ = generate(n=n_images, seed=0)
    tr, va, te = stratified_split(labels)
    x = to_tensor(images)
    rows = []
    for budget in budgets:
        for seed in seeds:
            idx = subsample_per_class(labels, tr, budget, seed=seed)
            for init in ("scratch", "pretrained"):
                if init == "scratch":
                    net, params = DefectNet(), None
                else:
                    net, params = finetune_model(backbone, freeze_blocks=freeze_blocks)
                fit(net, x[idx], labels[idx], x[va], labels[va], seed=seed, trainable=params)
                rep = evaluate(labels[te], predict_proba(net, x[te]))
                rows.append({"per_class": budget, "seed": seed, "init": init,
                             "macro_f1": rep["macro_f1"], "defect_pr_auc": rep["defect"]["pr_auc"]})
    meta = {"pretrain_seconds": pretrain_s,
            "pretext_val_f1": max(h["val_macro_f1"] for h in pre_hist),
            "total_seconds": time.perf_counter() - t0}
    return pd.DataFrame(rows), meta


def to_markdown(results: pd.DataFrame, meta: dict) -> str:
    agg = results.groupby(["per_class", "init"]).agg(
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        auc=("defect_pr_auc", "mean"), auc_sd=("defect_pr_auc", "std")).reset_index()
    lines = ["# Label-budget experiment: scratch vs CutPaste-pretrained backbone", "",
             f"Test split of the default 2,000-image set; mean +/- sd over {results['seed'].nunique()} "
             "seeds (different labelled subsets). Pretrained runs fine-tune with the first conv block "
             f"frozen. Pretext val macro F1 {meta['pretext_val_f1']:.3f}; pretraining took "
             f"{meta['pretrain_seconds']:.0f} s, the whole experiment {meta['total_seconds'] / 60:.1f} min "
             "on CPU. Regenerate with `python -m defectdet experiment --write`.", "",
             "| Labelled per class | Init | Macro F1 | Defect PR-AUC |", "|---|---|---|---|"]
    for r in agg.itertuples():
        lines.append(f"| {r.per_class} | {r.init} | {r.f1:.3f} +/- {r.f1_sd:.3f} | {r.auc:.3f} +/- {r.auc_sd:.3f} |")
    return "\n".join(lines) + "\n"
