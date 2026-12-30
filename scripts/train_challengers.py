"""Train calibrated XGBoost and Model 4 candidates without changing the serving model."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from scripts.config import (
    ARTIFACTS_DIR, DB_PATH, FEAT_M4, MODEL_REGISTRY_PATH, RAW_DATA_DIR, resolve_model_dir,
)
from scripts.evaluation_utils import calendar_span_days, calibration_summary, validate_binary_probabilities
from scripts.inference_engine import validate_frame
from scripts.model_comparison import PROMOTION_POLICY, operating_metrics
from scripts.model_registry import import_existing_champion, register_version
from scripts.modeling import freeze_target_encodings, velocity_forest
from scripts.single_model import FAMILIES, CalibratedDetector, fit_platt, select_calibrator
from scripts.train_models import chronological_split


def load_windows(db_path, raw_data_dir):
    # Read the training keys directly so a mart built on another OS remains usable.
    columns = ", ".join(f"f.{name}" for name in FEAT_M4)
    with duckdb.connect(str(db_path), read_only=True) as con:
        train = con.execute(f"""
            SELECT f.trans_num, f.trans_date_trans_time, f.is_fraud, f.hour, {columns},
                   t.category, t.state, t.merchant
            FROM fct_fraud_features f
            LEFT JOIN read_csv_auto(?, types={{'trans_num': 'VARCHAR'}}) t USING (trans_num)
            WHERE f.evaluation_role = 'model_development' AND f.dataset_split = 'train'
            ORDER BY f.trans_date_trans_time, f.trans_num
        """, [str(raw_data_dir / "fraudTrain.csv")]).df()
        development = con.execute(f"""
            SELECT f.trans_num, f.trans_date_trans_time, f.is_fraud, f.hour, {columns}
            FROM fct_fraud_features f
            WHERE f.evaluation_role = 'development_holdout'
            ORDER BY f.trans_date_trans_time, f.trans_num
        """).df()
    if train[["category", "state", "merchant"]].isna().any().any():
        raise ValueError("Training reference keys are incomplete")
    for frame in (train, development):
        validate_frame(frame)
        if frame.trans_date_trans_time.isna().any() or frame.trans_num.duplicated().any():
            raise ValueError("Missing timestamps or duplicate transaction identifiers")
    if (train.trans_date_trans_time.max() >= development.trans_date_trans_time.min()
            or development.trans_num.isin(train.trans_num).any()):
        raise ValueError("Development holdout must follow training without overlap")
    return train, development


def fitting_windows(train, *, xgboost_85=False):
    fractions = (0.85, 0.075, 0.075) if xgboost_85 else (0.70, 0.15, 0.15)
    base, calibration, threshold = chronological_split(train, fractions)
    for frame in (base, calibration, threshold):
        if set(frame.is_fraud.unique()) != {0, 1}:
            raise ValueError("Each fitting window requires fraud and non-fraud observations")
    # Rebuild maps as of each boundary. Within-window labels must never update them.
    earlier = train[train.trans_date_trans_time < threshold.trans_date_trans_time.min()]
    return (base, freeze_target_encodings(base, calibration),
            freeze_target_encodings(earlier, threshold))


def choose_threshold(labels, probabilities, *, max_alerts=None):
    """Maximize F1 over feasible cutoffs, counting all ties at the cutoff as alerts."""
    y, p = validate_binary_probabilities(labels, probabilities)
    if np.unique(y).size != 2:
        raise ValueError("Threshold selection requires both classes")
    precision, recall, thresholds = precision_recall_curve(y, p)
    # The trailing precision/recall pair has no corresponding cutoff.
    f1 = (2 * precision * recall / np.maximum(precision + recall, 1e-15))[:-1]
    if max_alerts is not None:
        if type(max_alerts) is not int or max_alerts < 1:
            raise ValueError("Alert budget must be a positive integer")
        # searchsorted with side='left' preserves the serving rule score >= cutoff.
        counts = len(p) - np.searchsorted(np.sort(p), thresholds, side="left")
        if not (counts <= max_alerts).any():
            raise ValueError("No nonempty alert set fits the budget without splitting tied scores")
        f1[counts > max_alerts] = -1
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def fit_detector(family, windows, *, jobs, fast=False, xgboost_85=False):
    base, calibration, threshold = windows
    if xgboost_85 and family != "xgboost":
        raise ValueError("The 85% recipe is specific to XGBoost")
    if family == "model_4":
        # Keep the original scaler so this is an exact standalone recipe control.
        estimator = make_pipeline(StandardScaler(), velocity_forest(jobs, fast))
    elif family == "xgboost":
        estimator = XGBClassifier(
            n_estimators=40 if fast else 350, max_depth=6, learning_rate=0.08,
            min_child_weight=5, subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
            tree_method="hist", objective="binary:logistic", random_state=42, n_jobs=jobs,
        )
    else:
        raise ValueError("Unknown challenger family")
    estimator.fit(base[FEAT_M4].to_numpy(), base.is_fraud.to_numpy())
    raw = estimator.predict_proba(calibration[FEAT_M4].to_numpy())[:, 1]
    if xgboost_85:
        calibrator = fit_platt(raw, calibration.is_fraud)
        selection = {"method": "platt", "selection": "prespecified", "fit_rows": len(calibration)}
    else:
        calibrator, selection = select_calibrator(
            raw, calibration.is_fraud.to_numpy(), calibration.trans_date_trans_time,
        )
    model = CalibratedDetector(family, estimator, calibrator)
    scores = model.predict(threshold)
    days = calendar_span_days(threshold.trans_date_trans_time)
    budget = None
    selected_on = "maximum F1 on final 15% of training"
    if xgboost_85:
        daily_limit = PROMOTION_POLICY["max_alerts_per_day"]
        budget = int(days * daily_limit)
        selected_on = f"maximum F1 on final 7.5% of training at <= {daily_limit:g} alerts/day on average"
    cutoff, f1 = choose_threshold(threshold.is_fraud, scores, max_alerts=budget)
    return model, {
        "family": family, "features": FEAT_M4, "calibration": selection,
        "recipe": "xgboost_85_platt" if xgboost_85 else "paired_70",
        "threshold_selected_on": selected_on,
        "threshold_window": {
            **operating_metrics(threshold.is_fraud, scores, cutoff, threshold.trans_date_trans_time),
            "calendar_days": days,
            "max_alerts": budget,
        },
        "optimal_threshold": cutoff, "threshold_f1": f1, "fast": fast, "jobs": jobs,
    }


def save_candidate(model, metrics, development, *, artifacts_dir, registry_path):
    scores = model.predict(development)
    labels = development.is_fraud.to_numpy()
    outcome = operating_metrics(
        labels, scores, metrics["optimal_threshold"], development.trans_date_trans_time,
    )
    outcome.update(calibration_summary(labels, scores))
    outcome["roc_auc"] = float(roc_auc_score(labels, scores))
    now = datetime.now(timezone.utc)
    suffix = "xgboost85" if metrics.get("recipe") == "xgboost_85_platt" else model.family
    version = f"v_{now:%Y%m%d_%H%M%S_%f}_{suffix}"
    directory = artifacts_dir / version
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        **metrics, "version": version, "trained_at": now.isoformat(),
        "development": outcome, "evaluation_role": "development_holdout",
        "locked_scored": False, "historically_pristine": False,
    }
    joblib.dump(model, directory / "detector.joblib")
    (directory / "meta_threshold.txt").write_text(str(metrics["optimal_threshold"]), encoding="utf-8")
    (directory / "training_metrics.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    register_version(version, artifacts_dir=artifacts_dir, registry_path=registry_path)
    return version


def window_info(frame):
    return {
        "rows": len(frame), "positives": int(frame.is_fraud.sum()),
        "start": str(frame.trans_date_trans_time.min()), "end": str(frame.trans_date_trans_time.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    recipe = parser.add_mutually_exclusive_group()
    recipe.add_argument("--family", choices=list(FAMILIES), help="Default: train both 70%% models")
    recipe.add_argument("--xgboost-85", action="store_true",
                        help="Train only XGBoost with an 85%% fit, Platt scaling and a capacity limit")
    parser.add_argument("--fast", action="store_true", help="Small fixture runs only")
    args = parser.parse_args()
    jobs = int(os.environ.get("AEGIS_TRAINING_JOBS", "-1"))
    if jobs == 0 or jobs < -1:
        parser.error("AEGIS_TRAINING_JOBS must be positive or -1")
    registry = import_existing_champion()
    champion = registry["champion"]
    if not champion or resolve_model_dir().name != champion:
        parser.error("An existing registered champion and serving pointer are required")
    print(f"Serving baseline: {champion}. Loading training and development rows.", flush=True)
    train, development = load_windows(DB_PATH, RAW_DATA_DIR)
    digest = hashlib.sha256(pd.util.hash_pandas_object(train, index=False).values.tobytes()).hexdigest()
    windows = fitting_windows(train, xgboost_85=args.xgboost_85)
    del train
    splits = dict(zip(("base", "calibration", "threshold"), map(window_info, windows)))
    splits["development_holdout"] = window_info(development)
    print(json.dumps(splits), flush=True)
    selected = "xgboost" if args.xgboost_85 else args.family
    for family in ([selected] if selected else FAMILIES):
        print(f"Training {family} on {len(FEAT_M4)} features", flush=True)
        model, metadata = fit_detector(
            family, windows, jobs=jobs, fast=args.fast, xgboost_85=args.xgboost_85,
        )
        metadata.update(windows=splits, training_data_sha256=digest, baseline_version=champion)
        version = save_candidate(
            model, metadata, development, artifacts_dir=ARTIFACTS_DIR,
            registry_path=MODEL_REGISTRY_PATH,
        )
        print(f"Registered candidate {version} ({model.method}). No promotion requested.", flush=True)


if __name__ == "__main__":
    main()
