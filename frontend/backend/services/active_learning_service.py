"""Active learning uncertainty sampling engine for ComplementNB.

Note: ComplementNB `predict_proba` returns softmax-normalized comparative scores
(uncalibrated), NOT calibrated probabilities. Entropy and margin thresholds here
are therefore operational sampling heuristics, not guaranteed error probabilities.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Operational default thresholds derived from ComplementNB score characteristics
DEFAULT_LOW_SCORE_THRESHOLD = 0.70
DEFAULT_SMALL_MARGIN_THRESHOLD = 0.25
DEFAULT_HIGH_ENTROPY_THRESHOLD = 0.85


def compute_uncertainty_metrics(
    probabilities: list[dict[str, Any]],
    low_score_threshold: float = DEFAULT_LOW_SCORE_THRESHOLD,
    small_margin_threshold: float = DEFAULT_SMALL_MARGIN_THRESHOLD,
    high_entropy_threshold: float = DEFAULT_HIGH_ENTROPY_THRESHOLD,
) -> dict[str, Any]:
    """Compute uncalibrated score-based uncertainty heuristics."""
    if not probabilities:
        return {
            "top_score": None,
            "second_score": None,
            "margin": None,
            "entropy": None,
            "flagged": False,
            "sampling_reason": None,
            "calibration_note": "Uncalibrated comparative scores — not true probabilities.",
        }

    vals = sorted([float(p.get("probability", 0.0)) for p in probabilities], reverse=True)
    top = vals[0]
    second = vals[1] if len(vals) > 1 else 0.0
    margin = top - second

    arr = np.clip(np.array(vals, dtype=float), 1e-12, 1.0)
    arr = arr / arr.sum()
    entropy = float(-np.sum(arr * np.log(arr)))

    reasons: list[str] = []
    if top < low_score_threshold:
        reasons.append(f"low_comparative_score (<{low_score_threshold})")
    if margin < small_margin_threshold:
        reasons.append(f"small_margin (<{small_margin_threshold})")
    if entropy > high_entropy_threshold:
        reasons.append(f"high_entropy (>{high_entropy_threshold})")

    return {
        "top_score": round(top, 4),
        "second_score": round(second, 4),
        "margin": round(margin, 4),
        "entropy": round(entropy, 4),
        "max_possible_entropy": round(math.log(max(len(vals), 2)), 4),
        "flagged": bool(reasons),
        "sampling_reason": "; ".join(reasons) if reasons else None,
        "calibration_note": "Uncalibrated comparative scores — not true probabilities.",
    }


def rank_uncertain_samples(
    records: list[dict[str, Any]],
    strategy: str = "entropy",
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Select the top_k most uncertain unique feedback records by strategy."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for r in records:
        rid = str(r.get("id", ""))
        if rid and rid not in seen:
            seen.add(rid)
            unique.append(r)

    if strategy == "least_confidence":
        ranked = sorted(unique, key=lambda r: float(r.get("comparative_score") if r.get("comparative_score") is not None else 1.0))
    elif strategy == "margin":
        ranked = sorted(unique, key=lambda r: float(r.get("score_margin") if r.get("score_margin") is not None else 1.0))
    else:  # default: entropy
        ranked = sorted(unique, key=lambda r: float(r.get("predictive_entropy") if r.get("predictive_entropy") is not None else -1.0), reverse=True)

    return ranked[: max(1, int(top_k))]
