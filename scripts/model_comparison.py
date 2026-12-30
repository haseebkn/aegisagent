"""Paired champion/challenger evaluation on one chronological holdout window."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from scripts.evaluation_utils import calendar_span_days, calibration_summary, validate_binary_probabilities


class ComparisonError(RuntimeError):
    pass


PROMOTION_POLICY = {
    "noninferiority_margin": 0.01,
    "recall_tolerance": 0.02,
    "brier_tolerance": 0.0001,
    "max_relative_brier_increase": 0.05,
    "max_alerts_per_day": 10.0,
}


def promotion_gates(champion, candidate, lower_bound, policy):
    """Use the same limits for scoring a comparison and verifying one at promotion."""
    allowed_increase = min(
        policy["brier_tolerance"],
        champion["brier"] * policy["max_relative_brier_increase"],
    )
    return {
        "paired_pr_auc_noninferiority": lower_bound >= -policy["noninferiority_margin"],
        "recall_noninferiority": candidate["recall"] >= champion["recall"] - policy["recall_tolerance"],
        "calibration_noninferiority": candidate["brier"] <= champion["brier"] + allowed_increase,
        "alert_capacity": candidate["alerts_per_day"] <= policy["max_alerts_per_day"],
    }


def operating_metrics(y, probabilities, threshold, timestamps) -> dict[str, float | int]:
    y, probabilities = validate_binary_probabilities(y, probabilities)
    if isinstance(threshold, bool) or not np.isscalar(threshold) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ComparisonError("Threshold must be a finite probability")
    if len(timestamps) != len(y):
        raise ComparisonError("Timestamps must match evaluation rows")
    predicted = probabilities >= threshold
    positives = y == 1
    true_positive = predicted & positives
    days = calendar_span_days(timestamps)
    return {
        "pr_auc": float(average_precision_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "threshold": float(threshold),
        "alerts": int(predicted.sum()),
        "alerts_per_day": float(predicted.sum() / days),
        "precision": float(true_positive.sum() / predicted.sum()) if predicted.any() else 0.0,
        "recall": float(true_positive.sum() / positives.sum()) if positives.any() else 0.0,
    }


def development_diagnostics(y, probabilities, threshold, amounts):
    """Dollar coverage and calibration, including the actual queue of alerts."""
    from scripts.calibration import reliability

    y, p = validate_binary_probabilities(y, probabilities)
    amounts = np.asarray(amounts, dtype=float)
    if amounts.shape != y.shape or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ComparisonError("Amounts must be finite, nonnegative and match the evaluation rows")
    flagged = p >= threshold
    fraud = y == 1
    total = float(amounts[fraud].sum())
    captured = float(amounts[fraud & flagged].sum())
    return {
        **calibration_summary(y, p),
        "roc_auc": float(roc_auc_score(y, p)),
        "fraud_amount_total": round(total, 2),
        "fraud_amount_captured": round(captured, 2),
        "fraud_amount_recall": captured / total if total else None,
        "reliability_uniform": reliability(y, p, strategy="uniform"),
        "alert_region": {
            "mean_score": float(p[flagged].mean()),
            "observed_rate": float(y[flagged].mean()),
            "gap": float(p[flagged].mean() - y[flagged].mean()),
        } if flagged.any() else None,
    }


def _day_weighted_ap(y, scores, day_index):
    """Sort once. Repeating a sampled day k times gives every row in it weight k."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order) - 1]
    ordered_days = day_index[order]
    positive = y[order].astype(bool)

    def average_precision(day_counts):
        weights = day_counts[ordered_days]
        totals = np.cumsum(weights)[group_ends]
        positives = np.cumsum(weights * positive)[group_ends]
        # Only thresholds with a positive recall increment contribute to AP.
        # Evaluate after all ties, including isotonic plateaus, have been added.
        increments = np.diff(positives, prepend=0)
        used = increments > 0
        return float(np.sum(increments[used] * (positives[used] / totals[used])) / positives[-1])

    return average_precision


def paired_day_block_pr_auc_delta(
    y,
    champion_probabilities,
    candidate_probabilities,
    timestamps,
    *,
    samples: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap candidate-minus-champion PR AUC by resampling whole calendar days."""
    if type(samples) is not int or samples < 20:
        raise ComparisonError("At least 20 paired bootstrap samples are required")
    y, champion = validate_binary_probabilities(y, champion_probabilities)
    _, candidate = validate_binary_probabilities(y, candidate_probabilities)
    span = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if len(span) != len(y) or span.hasnans:
        raise ComparisonError("Valid timestamps must match evaluation rows")
    days = span.normalize().to_numpy()
    unique_days, day_index = np.unique(days, return_inverse=True)
    if len(unique_days) < 2:
        raise ComparisonError("Paired comparison requires at least two calendar days")
    positive_counts = np.bincount(day_index, weights=y)
    negative_counts = np.bincount(day_index, weights=1 - y)
    champion_ap = _day_weighted_ap(y, champion, day_index)
    candidate_ap = _day_weighted_ap(y, candidate, day_index)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(samples):
        selected = rng.choice(len(unique_days), size=len(unique_days), replace=True)
        counts = np.bincount(selected, minlength=len(unique_days))
        if not (counts @ positive_counts and counts @ negative_counts):
            continue
        deltas.append(candidate_ap(counts) - champion_ap(counts))
    if len(deltas) < max(20, samples // 4):
        raise ComparisonError("Too few valid paired bootstrap samples; evaluation is inconclusive")
    return tuple(float(value) for value in np.quantile(deltas, [0.025, 0.975]))


def build_comparison(
    *,
    champion_version: str,
    candidate_version: str,
    champion_manifest_sha256: str,
    candidate_manifest_sha256: str,
    y,
    timestamps,
    champion_probabilities,
    candidate_probabilities,
    champion_threshold: float,
    candidate_threshold: float,
    bootstrap_samples: int = 500,
    noninferiority_margin: float = PROMOTION_POLICY["noninferiority_margin"],
    recall_tolerance: float = PROMOTION_POLICY["recall_tolerance"],
    brier_tolerance: float = PROMOTION_POLICY["brier_tolerance"],
    max_relative_brier_increase: float = PROMOTION_POLICY["max_relative_brier_increase"],
    max_alerts_per_day: float = PROMOTION_POLICY["max_alerts_per_day"],
) -> dict[str, Any]:
    policy = {
        "noninferiority_margin": noninferiority_margin,
        "recall_tolerance": recall_tolerance,
        "brier_tolerance": brier_tolerance,
        "max_relative_brier_increase": max_relative_brier_increase,
        "max_alerts_per_day": max_alerts_per_day,
    }
    if any(type(value) not in {int, float} or not np.isfinite(value) or value < 0 for value in policy.values()):
        raise ComparisonError("Policy limits must be finite nonnegative numbers")
    champion = operating_metrics(y, champion_probabilities, champion_threshold, timestamps)
    candidate = operating_metrics(y, candidate_probabilities, candidate_threshold, timestamps)
    interval = paired_day_block_pr_auc_delta(
        y,
        champion_probabilities,
        candidate_probabilities,
        timestamps,
        samples=bootstrap_samples,
    )
    gates = promotion_gates(champion, candidate, interval[0], policy)
    return {
        "schema_version": 1,
        "evaluation_role": "development_holdout",
        "historically_pristine": False,
        "bootstrap_samples": bootstrap_samples,
        "champion_version": champion_version,
        "candidate_version": candidate_version,
        "champion_manifest_sha256": champion_manifest_sha256,
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "rows": len(y),
        "positives": int(np.asarray(y).sum()),
        "champion": champion,
        "candidate": candidate,
        "paired_pr_auc_delta_ci_95": list(interval),
        "policy": policy,
        "gates": gates,
        "eligible": all(gates.values()),
        "caveat": (
            "Eligibility is a development-window governance gate, not evidence of "
            "external validity or authorization for automatic promotion."
        ),
    }


def write_report(path: str | Path, report: dict[str, Any]) -> str:
    """Atomically publish the report and return the digest of the bytes we wrote."""
    content = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        return hashlib.sha256(content).hexdigest()
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
