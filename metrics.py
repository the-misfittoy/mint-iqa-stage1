"""Loss and correlation metrics for MINT-IQA Stage 1.

Supports both multi-perspective (AIGIQA2023+) and single-score (LIVE/KADID/CLIVE)
evaluation safely without crashing on small/constant batches.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats

PERSPECTIVE_NAMES = ("quality", "authenticity", "correspondence")


def masked_l1_loss(preds, targets, score_mask):
    """Compute mean L1 loss only over entries where ground-truth exists (`score_mask == 1`).

    Args:
        preds: Tensor [B, 3]
        targets: Tensor [B, 3]
        score_mask: Tensor [B, 3] with 1.0 for valid labels and 0.0 for missing labels.
    """
    import torch

    abs_err = torch.abs(preds - targets) * score_mask
    denom = score_mask.sum().clamp_min(1.0)
    return abs_err.sum() / denom


def safe_correlations(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    """Compute SROCC (Spearman), PLCC (Pearson), and KROCC (Kendall) safely."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.size < 2 or np.std(yt) == 0.0 or np.std(yp) == 0.0:
        return {"srocc": float("nan"), "plcc": float("nan"), "krocc": float("nan")}

    srocc = float(stats.spearmanr(yt, yp).statistic)
    plcc = float(stats.pearsonr(yt, yp).statistic)
    krocc = float(stats.kendalltau(yt, yp).statistic)
    return {"srocc": srocc, "plcc": plcc, "krocc": krocc}


def evaluate_predictions(
    all_targets: np.ndarray,
    all_preds: np.ndarray,
    all_masks: np.ndarray,
) -> Dict[str, object]:
    """Compute per-perspective and average SROCC/PLCC/KROCC over masked arrays of shape [N, 3]."""
    per_perspective: Dict[str, Dict[str, float]] = {}
    valid_sroccs = []
    valid_plccs = []
    valid_kroccs = []

    for col, name in enumerate(PERSPECTIVE_NAMES):
        mask = all_masks[:, col] > 0.5
        if mask.sum() == 0:
            continue
        metrics = safe_correlations(all_targets[mask, col], all_preds[mask, col])
        per_perspective[name] = metrics
        if not np.isnan(metrics["srocc"]):
            valid_sroccs.append(metrics["srocc"])
        if not np.isnan(metrics["plcc"]):
            valid_plccs.append(metrics["plcc"])
        if not np.isnan(metrics["krocc"]):
            valid_kroccs.append(metrics["krocc"])

    summary = {
        "per_perspective": per_perspective,
        "mean_srocc": float(np.mean(valid_sroccs)) if valid_sroccs else float("nan"),
        "mean_plcc": float(np.mean(valid_plccs)) if valid_plccs else float("nan"),
        "mean_krocc": float(np.mean(valid_kroccs)) if valid_kroccs else float("nan"),
    }
    return summary


def format_metrics(metrics: Dict[str, object]) -> str:
    """Format correlation metrics into a compact readable log string."""
    parts = []
    per = metrics["per_perspective"]
    for name in PERSPECTIVE_NAMES:
        if name not in per:
            continue
        m = per[name]
        parts.append(
            f"{name[:4].upper()}: SROCC={m['srocc']:.4f} PLCC={m['plcc']:.4f} KROCC={m['krocc']:.4f}"
        )
    parts.append(
        f"MEAN: SROCC={metrics['mean_srocc']:.4f} PLCC={metrics['mean_plcc']:.4f}"
    )
    return " | ".join(parts)
