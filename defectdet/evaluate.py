"""Per-class precision/recall, confusion matrix and defect-vs-ok metrics.

For quality control the key question is binary: should this part be pulled
from the line? The defect score is 1 - P(ok), and the report includes its
precision-recall AUC and the precision/recall at a chosen threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from .synth import CLASSES


def defect_score(proba: np.ndarray) -> np.ndarray:
    return 1.0 - proba[:, 0]


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = proba.argmax(1)
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    is_defect = y_true != 0
    score = defect_score(proba)
    flagged = score >= threshold
    tp = int((flagged & is_defect).sum())
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f.mean()),
        "per_class": {CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                   "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "defect": {
            "pr_auc": float(average_precision_score(is_defect, score)),
            "threshold": threshold,
            "precision": tp / max(int(flagged.sum()), 1),
            "recall": tp / max(int(is_defect.sum()), 1),
            "missed": int((~flagged & is_defect).sum()),
            "false_rejects": int((flagged & ~is_defect).sum()),
        },
    }


def format_report(rep: dict) -> str:
    lines = [f"accuracy {rep['accuracy']:.3f}   macro F1 {rep['macro_f1']:.3f}", "",
             f"{'class':<9}{'prec':>7}{'rec':>7}{'f1':>7}{'n':>6}"]
    for name, c in rep["per_class"].items():
        lines.append(f"{name:<9}{c['precision']:>7.3f}{c['recall']:>7.3f}{c['f1']:>7.3f}{c['support']:>6}")
    lines += ["", "confusion (rows = true): " + " ".join(c[:5] for c in CLASSES)]
    for name, row in zip(CLASSES, rep["confusion"]):
        lines.append(f"  {name:<8}" + "".join(f"{v:>6}" for v in row))
    d = rep["defect"]
    lines += ["", f"defect vs ok: PR-AUC {d['pr_auc']:.3f}; at threshold {d['threshold']:.2f} "
              f"precision {d['precision']:.3f}, recall {d['recall']:.3f} "
              f"({d['missed']} missed, {d['false_rejects']} false rejects)"]
    return "\n".join(lines)


def threshold_for_recall(y_true: np.ndarray, proba: np.ndarray, target: float = 0.95) -> float:
    """Highest defect-score threshold that still catches `target` of the defects.

    Chosen on validation data. On a production line a missed defect usually
    costs more than a false reject, so the operating point is set by recall.
    """
    scores = np.sort(defect_score(proba)[y_true != 0])
    if len(scores) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(scores)))
    return float(scores[k])
