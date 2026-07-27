"""Command line: python -m defectdet {generate,pretrain,train,evaluate} ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import stratified_split, subsample_per_class, to_tensor
from .evaluate import evaluate, format_report
from .model import DefectNet
from .synth import generate


def _load(path):
    d = np.load(path)
    return d["images"], d["labels"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="defectdet", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write a synthetic image set (.npz)")
    g.add_argument("--n", type=int, default=2000)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="out/images.npz")

    pt = sub.add_parser("pretrain", help="self-supervised CutPaste pretraining of the backbone")
    pt.add_argument("--n", type=int, default=3000)
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--out", default="out/backbone.pt")

    t = sub.add_parser("train", help="train the defect classifier")
    t.add_argument("--data", default="out/images.npz")
    t.add_argument("--backbone", default=None, help="pretrained backbone to fine-tune")
    t.add_argument("--freeze-blocks", type=int, default=1)
    t.add_argument("--per-class", type=int, default=None, help="labelled images per class to use")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--target-recall", type=float, default=0.95,
                   help="defect recall the reject threshold is set for (on validation)")
    t.add_argument("--out", default="out/model.pt")

    e = sub.add_parser("evaluate", help="report on the test split")
    e.add_argument("--data", default="out/images.npz")
    e.add_argument("--model", default="out/model.pt")
    e.add_argument("--json", action="store_true")

    args = p.parse_args(argv)

    if args.command == "generate":
        images, labels, tex, masks = generate(n=args.n, seed=args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, images=images, labels=labels, textures=tex, masks=masks)
        print(f"wrote {len(images)} images ({np.bincount(labels).tolist()} per class) to {args.out}")

    elif args.command == "pretrain":
        from .pretrain import pretrain_backbone, save_backbone

        backbone, history = pretrain_backbone(n=args.n, epochs=args.epochs, verbose=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_backbone(backbone, args.out)
        print(f"pretext val macro F1 {max(h['val_macro_f1'] for h in history):.3f}; saved {args.out}")

    elif args.command == "train":
        from .train import fit

        images, labels = _load(args.data)
        tr, va, _ = stratified_split(labels)
        if args.per_class:
            tr = subsample_per_class(labels, tr, args.per_class)
        x = to_tensor(images)
        if args.backbone:
            from .pretrain import finetune_model, load_backbone

            net, params = finetune_model(load_backbone(args.backbone), freeze_blocks=args.freeze_blocks)
        else:
            net, params = DefectNet(), None
        history = fit(net, x[tr], labels[tr], x[va], labels[va], epochs=args.epochs,
                      trainable=params, verbose=True)
        from .evaluate import threshold_for_recall
        from .train import predict_proba

        threshold = threshold_for_recall(labels[va], predict_proba(net, x[va]), args.target_recall)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), args.out)
        Path(args.out).with_suffix(".json").write_text(json.dumps(
            {"threshold": threshold, "target_recall": args.target_recall, "train_images": len(tr),
             "history": history}, indent=1), encoding="utf-8")
        print(f"trained on {len(tr)} images, best val macro F1 "
              f"{max(h['val_macro_f1'] for h in history):.3f}; reject threshold {threshold:.3f}; saved {args.out}")

    elif args.command == "evaluate":
        from .train import predict_proba

        images, labels = _load(args.data)
        _, _, te = stratified_split(labels)
        net = DefectNet()
        net.load_state_dict(torch.load(args.model, weights_only=True))
        meta = Path(args.model).with_suffix(".json")
        threshold = json.loads(meta.read_text())["threshold"] if meta.exists() else 0.5
        rep = evaluate(labels[te], predict_proba(net, to_tensor(images[te])), threshold=threshold)
        print(json.dumps(rep, indent=2) if args.json else format_report(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
