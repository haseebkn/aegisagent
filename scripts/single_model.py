"""Calibrated single-detector scoring shared by training and serving."""

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from scripts.config import FEAT_M4
from scripts.evaluation_utils import calibration_summary, validate_binary_probabilities

FAMILIES = {"xgboost": "XGBoost", "model_4": "Model 4 random forest"}
METHODS = ("platt", "isotonic")


def _log_odds(scores):
    # Use margins for the sigmoid fit, including finite values for RF votes of 0 or 1.
    p = np.clip(np.asarray(scores, dtype=float), 1e-7, 1 - 1e-7)
    return (np.log(p) - np.log1p(-p)).reshape(-1, 1)


def fit_platt(scores, labels):
    """Fit a prespecified sigmoid on the supplied calibration window."""
    y, scores = validate_binary_probabilities(labels, scores)
    if np.unique(y).size != 2:
        raise ValueError("Platt calibration requires both classes")
    return LogisticRegression(C=1e6, max_iter=1000, tol=1e-9).fit(_log_odds(scores), y)


def _fit_calibrator(method, scores, y):
    if method == "platt":
        return fit_platt(scores, y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(scores, y)
    raise ValueError("Unsupported calibration method")


def calibrate(calibrator, scores):
    if isinstance(calibrator, LogisticRegression):
        return calibrator.predict_proba(_log_odds(scores))[:, 1]
    if isinstance(calibrator, IsotonicRegression):
        return calibrator.predict(scores)
    raise ValueError("Unsupported calibrator")


def select_calibrator(scores, labels, timestamps):
    """Fit on earlier rows, select by forward Brier score, refit on the middle window."""
    y, scores = validate_binary_probabilities(labels, scores)
    times = np.asarray(timestamps, dtype="datetime64[ns]")
    if (times.shape != y.shape or np.isnat(times).any() or (times[1:] < times[:-1]).any()):
        raise ValueError("Calibration timestamps must be valid and chronological")
    cut = int(np.searchsorted(times, times[2 * len(times) // 3], side="left"))
    if any(np.unique(part).size != 2 for part in (y[:cut], y[cut:])):
        raise ValueError("Both calibration fit and selection windows require both classes")
    validation = {"raw": calibration_summary(y[cut:], scores[cut:])}
    for method in METHODS:
        fitted = _fit_calibrator(method, scores[:cut], y[:cut])
        validation[method] = calibration_summary(y[cut:], calibrate(fitted, scores[cut:]))
    selected = min(METHODS, key=lambda key: validation[key]["brier"])
    return _fit_calibrator(selected, scores, y), {
        "method": selected,
        "selection": "lowest forward Brier score; Platt breaks ties; refit on full calibration window",
        "fit_rows": cut, "selection_rows": len(y) - cut,
        "fit_end": str(times[cut - 1]), "selection_start": str(times[cut]),
        "validation": validation,
    }


@dataclass
class CalibratedDetector:
    family: str
    estimator: object
    calibrator: object
    features: tuple[str, ...] = tuple(FEAT_M4)

    @property
    def method(self):
        if isinstance(self.calibrator, LogisticRegression):
            return "platt"
        if isinstance(self.calibrator, IsotonicRegression):
            return "isotonic"
        raise ValueError("Unsupported calibrator")

    def raw_scores(self, frame):
        if self.family not in FAMILIES or self.features != tuple(FEAT_M4):
            raise ValueError("Unsupported detector family or feature contract")
        raw = self.estimator.predict_proba(frame[FEAT_M4].to_numpy())[:, 1]
        if raw.shape != (len(frame),) or not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
            raise ValueError("Detector produced invalid probabilities")
        return raw

    def predict(self, frame):
        return calibrate(self.calibrator, self.raw_scores(frame))
