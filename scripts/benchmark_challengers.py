"""Summarize two recorded development comparisons and benchmark warm batch inference."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score

from scripts.config import ARTIFACTS_DIR, DB_PATH, FEAT_M4, MODEL_REGISTRY_PATH, resolve_model_dir
from scripts.evaluate import benchmark_latency
from scripts.evaluation_utils import calibration_summary, calendar_span_days
from scripts.inference_engine import load_models, run_inference
from scripts.model_comparison import PROMOTION_POLICY, write_report
from scripts.model_registry import (
    RegistryError, development_evidence, load_registry, verify_registered_artifacts,
)
from scripts.security import Permission, local_development_principal, require_permission
from scripts.single_model import CalibratedDetector, FAMILIES


def timed_batch(sample, models, runs):
    """Time the same single-worker workload without changing persisted estimators."""
    estimators = [models[0].estimator] if isinstance(models[0], CalibratedDetector) else models[:-1]
    for estimator in estimators:
        options = {key: 1 for key in estimator.get_params() if key.split("__")[-1] == "n_jobs"}
        if options:
            estimator.set_params(**options)
    run_inference(sample, *models)
    return benchmark_latency(sample, models, runs)


def recorded_comparison(directory, registry, data_digest):
    """Read exactly the report bytes bound to the comparison event."""
    version = directory.name
    record = registry["versions"][version]
    champion = registry["champion"]
    expected = record.get("comparison_report_sha256")
    if record["status"] != "candidate" or not expected:
        raise RegistryError("Run model_ops compare for each registered candidate first")
    content = (directory / "promotion_report.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise RegistryError("Recorded comparison report changed")
    report = json.loads(content)
    if report.get("policy") != PROMOTION_POLICY:
        raise RegistryError("Repeat comparison under the current promotion policy")
    if (report["champion_version"] != champion or report["candidate_version"] != version
            or report["champion_manifest_sha256"] != registry["versions"][champion]["manifest_sha256"]
            or report["candidate_manifest_sha256"] != record["manifest_sha256"]
            or report["evaluation_role"] != "development_holdout"
            or report["evaluation_data_sha256"] != data_digest):
        raise RegistryError("Repeat comparison against the current champion and development data")
    return report


def benchmark(candidates, *, principal, artifacts_dir=ARTIFACTS_DIR, registry_path=MODEL_REGISTRY_PATH,
              db_path=DB_PATH, runs=7):
    require_permission(principal, Permission.COMPARE_MODELS)
    registry = load_registry(registry_path)
    champion = registry["champion"]
    if not champion or resolve_model_dir(artifacts_dir).name != champion:
        raise RegistryError("Serving baseline is missing or has changed")
    frame, digest = development_evidence(db_path)
    versions = [champion, *candidates]
    directories = {v: verify_registered_artifacts(registry, artifacts_dir, v) for v in versions}
    reports = {v: recorded_comparison(directories[v], registry, digest) for v in candidates}
    metadata = {
        v: json.loads((directories[v] / "training_metrics.json").read_text(encoding="utf-8"))
        for v in candidates
    }
    if len(candidates) != len(FAMILIES) or {m.get("family") for m in metadata.values()} != set(FAMILIES):
        raise RegistryError("Provide one XGBoost and one standalone Model 4 candidate")
    reference = metadata[candidates[0]]
    common = ("training_data_sha256", "windows", "fast", "features", "baseline_version")
    if (reference["features"] != FEAT_M4 or reference["baseline_version"] != champion
            or any(m[key] != reference[key] for m in metadata.values() for key in common)):
        raise RegistryError("Candidates must share training data, windows, feature contract and baseline")

    report = {
        "schema_version": 1,
        "champion": champion,
        "evaluation_role": "development_holdout",
        "historically_pristine": False,
        "locked_scored_in_experiment": False,
        "evaluation_data_sha256": digest,
        "calendar_days": calendar_span_days(frame.trans_date_trans_time),
        "rows": len(frame), "positives": int(frame.is_fraud.sum()),
        "training": {key: reference[key] for key in common},
        "seed": 42,
        "timing_protocol": "First 5000 ordered development rows or fewer, n_jobs=1 for timing only, one warm-up batch, "
                           "validation and scoring included, model loading and database access excluded.",
        "artifact_protocol": "Sum of registered files, including threshold and training metadata.",
        "environment": {"python": platform.python_version(), "os": platform.system(),
                        **{module.__name__: module.__version__ for module in
                           (xgboost, sklearn, joblib, np, pd, duckdb)}},
        "models": {},
    }
    sample = frame.iloc[:5000]
    for version in versions:
        directory = directories[version]
        record = registry["versions"][version]
        models = load_models(directory)
        result = {
            "manifest_sha256": record["manifest_sha256"],
            "artifact_bytes": sum((directory / name).stat().st_size for name in record["manifest"]),
        }
        if version == champion:
            result["family"] = models[0].family if isinstance(models[0], CalibratedDetector) else "ensemble"
            result["metrics"] = reports[candidates[0]]["champion"]
        else:
            comparison = reports[version]
            info = metadata[version]
            detector = models[0]
            if (not isinstance(detector, CalibratedDetector) or detector.family != info["family"]
                    or detector.method != info["calibration"]["method"]):
                raise RegistryError("Detector and calibration metadata disagree")
            raw = detector.raw_scores(frame)
            result.update(
                family=detector.family, calibration=info["calibration"],
                threshold_f1=info["threshold_f1"], training_jobs=info["jobs"],
                raw_development={"pr_auc": float(average_precision_score(frame.is_fraud, raw)),
                                 **calibration_summary(frame.is_fraud, raw)},
                metrics=comparison["candidate"],
                comparison_report_sha256=record["comparison_report_sha256"],
                governance={key: comparison[key] for key in (
                    "paired_pr_auc_delta_ci_95", "policy", "bootstrap_samples", "gates", "eligible",
                )},
            )
        result["latency"] = timed_batch(sample, models, runs)
        report["models"][version] = result
        del models
        verify_registered_artifacts(registry, artifacts_dir, version)
    current = load_registry(registry_path)
    if current["champion"] != champion or any(
        current["versions"][v] != registry["versions"][v] for v in versions
    ):
        raise RegistryError("Registry changed during benchmark")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs=2, required=True, metavar=("XGBOOST", "MODEL_4"))
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("reports/challenger_benchmark.json"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.output.resolve().is_relative_to(ARTIFACTS_DIR.resolve()):
        parser.error("Write benchmark output outside the model store")
    report = benchmark(args.candidates, principal=local_development_principal(), runs=args.runs)
    write_report(args.output, report)
    print(f"Development benchmark written to {args.output}. Champion unchanged.")


if __name__ == "__main__":
    main()
