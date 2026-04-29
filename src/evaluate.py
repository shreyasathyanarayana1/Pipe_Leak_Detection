"""
Step 7 — Evaluation.

Metrics
-------
- Precision (key — false alarms drive the excavation cost)
- Recall    (we still want to catch real leaks)
- F1
- ROC-AUC   (threshold-free)
- Custom business cost: FP_COST * FP + FN_COST * FN
- A `tune_threshold` helper that scans thresholds on the validation set and
  returns the one that minimizes business cost.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from . import config


def metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = config.FP_COST * fp + config.FN_COST * fn
    out = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": float(cost),
    }
    # ROC-AUC needs both classes present.
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = float("nan")
    return out


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                   grid: np.ndarray | None = None) -> tuple[float, dict]:
    """Scan thresholds and pick the one that minimizes business cost.

    Tie-break: prefer the threshold with higher precision (fewer false alarms),
    then higher recall.
    """
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    best = None
    for t in grid:
        m = metrics(y_true, y_prob, threshold=float(t))
        key = (m["cost"], -m["precision"], -m["recall"])
        if best is None or key < best[0]:
            best = (key, m)
    return float(best[1]["threshold"]), best[1]


def pretty(m: dict) -> str:
    return (
        f"thr={m['threshold']:.2f}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
        f"F1={m['f1']:.3f}  AUC={m.get('roc_auc', float('nan')):.3f}  "
        f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}  cost={m['cost']:.1f}"
    )
