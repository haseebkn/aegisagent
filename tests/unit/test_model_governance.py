import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import duckdb
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler

from scripts.case_management import CaseEvent, CaseRecord
from scripts import inference_engine, model_comparison, model_ops, model_registry
from scripts.config import FEAT_M2, FEAT_M3, FEAT_M4
from scripts.inference_engine import SCORED_FEATURES, load_models
from scripts.model_comparison import build_comparison
from scripts.model_registry import (
    REQUIRED_ARTIFACTS,
    RegistryError,
    compare_and_record,
    evaluate_registered_comparison,
    load_registry,
    promote_candidate,
    record_comparison,
    register_version,
    rollback_champion,
)
from scripts.operational_feedback import build_feedback_report
from scripts.security import (
    INVESTIGATOR,
    MODEL_GOVERNANCE_REVIEWER,
    PermissionDenied,
    principal_from_verified_claims,
)


def artifact_version(root, version, marker, *, bundle=None):
    directory = root / version
    directory.mkdir()
    for key, name, features in [
        ("model_2", "model_2_geo_rf.joblib", len(FEAT_M2)),
        ("model_3", "model_3_cat_xgb.joblib", len(FEAT_M3)),
        ("model_4", "model_4_vel_rf.joblib", len(FEAT_M4)),
        ("meta_model", "meta_model.joblib", 3),
    ]:
        model = bundle[key] if bundle else DummyClassifier(strategy="prior").fit(
            np.zeros((10, features)), [1] + [0] * 9
        )
        joblib.dump(model, directory / name)
    scaler = bundle["scaler_4"] if bundle else StandardScaler().fit(np.zeros((10, len(FEAT_M4))))
    joblib.dump(scaler, directory / "model_4_scaler.joblib")
    (directory / "meta_threshold.txt").write_text("0.5", encoding="utf-8")
    (directory / "training_metrics.json").write_text(json.dumps({"marker": marker}), encoding="utf-8")
    assert all((directory / name).exists() for name in REQUIRED_ARTIFACTS)
    return directory


@pytest.fixture(autouse=True)
def governed_holdout(tmp_path, monkeypatch):
    frame = pd.DataFrame({column: np.zeros(100) for column in SCORED_FEATURES})
    frame["amt"] = np.linspace(0, 1, len(frame))
    frame["trans_num"] = [f"txn-{index:03}" for index in range(100)]
    frame["is_fraud"] = [index % 10 == 0 for index in range(100)]
    frame["trans_date_trans_time"] = pd.date_range("2026-01-01", periods=100, freq="8h")
    frame["evaluation_role"] = "development_holdout"
    database = tmp_path / "holdout.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("CREATE TABLE fct_fraud_features AS SELECT * FROM frame")
    monkeypatch.setattr(model_registry, "DB_PATH", database)


def eligible_report(registry, candidate, root):
    return evaluate_registered_comparison(
        candidate, artifacts_dir=root, registry_path=root / "registry.json", bootstrap_samples=100,
    )


def governance_principal(role=MODEL_GOVERNANCE_REVIEWER):
    return principal_from_verified_claims(
        subject="governance-reviewer",
        roles=[role],
        provider="test-idp",
        organization_id="org-a",
    )


def test_cli_compares_real_forests_once_and_binds_the_published_report(tmp_path, monkeypatch, capsys):
    from scripts.modeling import fit_stacked_ensemble

    monkeypatch.setenv("AEGIS_TRAINING_JOBS", "2")
    monkeypatch.setenv("AEGIS_SECURITY_MODE", "development")
    monkeypatch.setenv("AEGIS_DEV_ROLES", MODEL_GOVERNANCE_REVIEWER)
    monkeypatch.setattr(model_ops, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(model_ops, "MODEL_REGISTRY_PATH", tmp_path / "registry.json")
    rng = np.random.default_rng(7)
    train = pd.DataFrame(rng.random((200, len(SCORED_FEATURES))), columns=SCORED_FEATURES)
    train["is_fraud"] = (train["amt"] > 0.8).astype(int)
    bundle = fit_stacked_ensemble(train.iloc[:150], train.iloc[150:], fast=True)
    for version in ("v1", "v2"):
        artifact_version(tmp_path, version, version, bundle=bundle)
        register_version(
            version, artifacts_dir=tmp_path, registry_path=model_ops.MODEL_REGISTRY_PATH,
            bootstrap_champion=version == "v1",
        )
    args = model_ops.parser().parse_args(
        ["compare", "--candidate", "v2", "--bootstrap-samples", "101"]
    )
    # Count real work directly. Waiting for parallel predictions to differ would be flaky.
    with (
        patch.object(inference_engine, "run_inference", wraps=inference_engine.run_inference) as score,
        patch.object(model_comparison, "paired_day_block_pr_auc_delta",
                     wraps=model_comparison.paired_day_block_pr_auc_delta) as bootstrap,
    ):
        args.function(args)
    assert score.call_count == 2
    bootstrap.assert_called_once()
    path = tmp_path / "v2" / "promotion_report.json"
    content = path.read_bytes()
    report = json.loads(content)
    assert report["bootstrap_samples"] == 101
    output = capsys.readouterr().out
    assert f"Promotion report: {path}" in output
    assert json.loads(output[output.index("{"):output.rindex("}") + 1]) == report
    registry = load_registry(model_ops.MODEL_REGISTRY_PATH)
    assert registry["champion"] == "v1"
    assert (tmp_path / "latest_version.txt").read_text() == "v1"
    event = registry["events"][-1]
    assert len(registry["events"]) == 3
    assert event["event_type"] == "candidate_compared"
    assert event["eligible"] == report["eligible"]
    assert event["report_sha256"] == hashlib.sha256(content).hexdigest()
    assert registry["versions"]["v2"]["comparison_report_sha256"] == event["report_sha256"]


@pytest.fixture
def registered_pair(tmp_path):
    paths = {"artifacts_dir": tmp_path, "registry_path": tmp_path / "registry.json"}
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version("v1", bootstrap_champion=True, **paths)
    register_version("v2", **paths)
    return paths


def test_compare_requires_permission_before_scoring(registered_pair):
    with patch.object(model_registry, "evaluate_registered_comparison") as evaluate:
        with pytest.raises(PermissionDenied):
            compare_and_record("v2", principal=governance_principal(INVESTIGATOR), **registered_pair)
        evaluate.assert_not_called()


@pytest.mark.parametrize("family", ["ensemble", "xgboost", "model_4"])
def test_deployment_preflight_uses_serving_contract(tmp_path, family):
    from scripts.single_model import CalibratedDetector, fit_platt

    # Windows' system bash is a WSL launcher. Use Git Bash for native Python.
    bash = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).parents[1] / "bin" / "bash.exe" if git else None
        if not bash or not bash.is_file():
            pytest.skip("Deployment preflight requires Git Bash on Windows")
    repo = Path(__file__).resolve().parents[2]
    shutil.copy(repo / "deploy.sh", tmp_path)
    shutil.copytree(repo / "scripts", tmp_path / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    root = tmp_path / "models_artifacts"
    root.mkdir()
    if family == "ensemble":
        artifact_version(root, "v1", "champion")
    else:
        directory = root / "v1"
        directory.mkdir()
        estimator = DummyClassifier().fit(np.zeros((2, len(FEAT_M4))), [0, 1])
        detector = CalibratedDetector(family, estimator, fit_platt([.1, .8], [0, 1]))
        joblib.dump(detector, directory / "detector.joblib")
        (directory / "meta_threshold.txt").write_text("0.5")
        (directory / "training_metrics.json").write_text("{}")
    register_version("v1", bootstrap_champion=True, artifacts_dir=root, registry_path=root / "registry.json")
    env = os.environ.copy()
    env.pop("MODELS_ARTIFACTS_DIR", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    result = subprocess.run(
        [bash, "deploy.sh", "--check"], cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Local artifact preflight passed" in result.stdout


@pytest.mark.parametrize("change", ["is_fraud = NOT is_fraud", "amt = amt + 0.5"])
def test_promotion_requires_current_holdout(tmp_path, registered_pair, change):
    principal = governance_principal()
    comparison = dict(registered_pair, principal=principal, bootstrap_samples=100)
    promotion = dict(
        registered_pair, principal=principal, report_path=tmp_path / "v2" / "promotion_report.json",
        rationale="Promote only on current development evidence.",
    )
    old = compare_and_record("v2", **comparison)
    assert old["eligible"]
    registry = registered_pair["registry_path"].read_bytes()
    with duckdb.connect(str(model_registry.DB_PATH)) as con:
        con.execute(f"UPDATE fct_fraud_features SET {change}")
    with pytest.raises(RegistryError, match="Development holdout changed"):
        promote_candidate("v2", **promotion)
    assert registered_pair["registry_path"].read_bytes() == registry
    assert (tmp_path / "latest_version.txt").read_text() == "v1"

    fresh = compare_and_record("v2", **comparison)
    assert fresh["evaluation_data_sha256"] != old["evaluation_data_sha256"]
    assert promote_candidate("v2", **promotion)["champion"] == "v2"


def test_promotion_fails_closed_when_holdout_is_unavailable(tmp_path, registered_pair):
    principal = governance_principal()
    compare_and_record("v2", principal=principal, bootstrap_samples=100, **registered_pair)
    with pytest.raises(RegistryError, match="Development holdout cannot be verified"):
        promote_candidate(
            "v2", principal=principal, report_path=tmp_path / "v2" / "promotion_report.json",
            rationale="Fail when the database is unavailable.",
            db_path=tmp_path / "absent.duckdb", **registered_pair,
        )
    assert load_registry(registered_pair["registry_path"])["champion"] == "v1"
    assert (tmp_path / "latest_version.txt").read_text() == "v1"


def test_benchmark_and_single_model_promotion_and_rollback(tmp_path, registered_pair):
    from scripts.benchmark_challengers import benchmark, recorded_comparison
    from scripts.dashboard_transactions import published_comparison
    from scripts.single_model import CalibratedDetector, _fit_calibrator
    from scripts.train_challengers import save_candidate

    principal = governance_principal()
    frame, digest = model_registry.development_evidence()
    estimator = DummyClassifier(strategy="prior").fit(frame[FEAT_M4].values, frame.is_fraud)
    versions = []
    for family, method in (("xgboost", "platt"), ("model_4", "isotonic")):
        calibrator = _fit_calibrator(method, np.full(len(frame), .1), frame.is_fraud.to_numpy())
        detector = CalibratedDetector(family, estimator, calibrator)
        metadata = dict(
            family=family, features=FEAT_M4, baseline_version="v1", fast=True, jobs=1,
            optimal_threshold=.5, threshold_f1=0, calibration={"method": method},
            windows={}, training_data_sha256="a" * 64,
        )
        version = save_candidate(detector, metadata, frame, **registered_pair)
        versions.append(version)
        report = compare_and_record(version, principal=principal, bootstrap_samples=100, **registered_pair)
        assert report["eligible"] and report["evaluation_data_sha256"] == digest
        assert report["candidate"]["alert_region"] is None

    with pytest.raises(PermissionDenied):
        benchmark(versions, principal=governance_principal(INVESTIGATOR), **registered_pair)
    result = benchmark(versions, principal=principal, db_path=model_registry.DB_PATH, runs=1, **registered_pair)
    assert result["champion"] == "v1"
    assert set(result["models"]) == {"v1", *versions}
    assert all(entry["latency"]["sample_rows"] == len(frame) and entry["artifact_bytes"] > 0
               for entry in result["models"].values())
    assert load_registry(tmp_path / "registry.json")["champion"] == "v1"
    summary = tmp_path / "benchmark.json"
    dashboard = dict(path=summary, registry_path=tmp_path / "registry.json")
    summary.write_text(json.dumps(result), encoding="utf-8")
    assert published_comparison("v1", **dashboard) is None  # fixture run
    result["training"]["fast"] = False
    summary.write_text(json.dumps(result), encoding="utf-8")
    metrics, rows = published_comparison("v1", **dashboard)
    assert len(rows) == 3 and metrics == result["models"]["v1"]["metrics"]
    assert published_comparison(versions[0], **dashboard) is None
    result["models"][versions[0]]["comparison_report_sha256"] = "wrong"
    summary.write_text(json.dumps(result), encoding="utf-8")
    assert published_comparison("v1", **dashboard) is None
    path = tmp_path / versions[0]
    registry = load_registry(tmp_path / "registry.json")
    with pytest.raises(RegistryError, match="development data"):
        recorded_comparison(path, registry, "different")
    promote_candidate(versions[0], principal=principal, report_path=path / "promotion_report.json",
                      rationale="Verify a transition to a single detector.", **registered_pair)
    assert isinstance(load_models(tmp_path)[0], CalibratedDetector)
    rollback_champion("v1", principal=principal, rationale="Verify restoration of the original stack.",
                      **registered_pair)
    assert len(load_models(tmp_path)) == 6
    (path / "promotion_report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RegistryError, match="report changed"):
        recorded_comparison(path, registry, digest)
    (path / "detector.joblib").write_bytes(b"tampered")
    with patch.object(inference_engine, "joblib_load") as deserialize:
        with pytest.raises(RegistryError, match="changed after registration"):
            load_models(path)
        deserialize.assert_not_called()
    (path / "meta_model.joblib").touch()
    with pytest.raises(RegistryError, match="mixes"):
        model_registry.artifact_manifest(path)


def test_compare_rejects_a_champion_change_during_unlocked_evaluation(tmp_path, registered_pair):
    identity = governance_principal()
    artifact_version(tmp_path, "v3", "another candidate")
    register_version("v3", **registered_pair)
    compare_and_record("v3", principal=identity, bootstrap_samples=100, **registered_pair)

    def evaluate_then_promote(*args, **kwargs):
        assert not lock.called
        report = evaluate_registered_comparison(*args, **kwargs)
        promote_candidate(
            "v3", principal=identity, rationale="Promote the other eligible candidate.",
            report_path=tmp_path / "v3" / "promotion_report.json", **registered_pair,
        )
        return report

    with (
        patch.object(model_registry, "_registry_lock", wraps=model_registry._registry_lock) as lock,
        patch.object(model_registry, "evaluate_registered_comparison", evaluate_then_promote),
        pytest.raises(RegistryError, match="current champion"),
    ):
        compare_and_record("v2", principal=identity, bootstrap_samples=100, **registered_pair)
    registry = load_registry(registered_pair["registry_path"])
    assert registry["champion"] == "v3"
    assert registry["events"][-1]["event_type"] == "candidate_promoted"
    assert not (tmp_path / "v2" / "promotion_report.json").exists()


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_compare_rechecks_artifacts_before_replacing_evidence(tmp_path, registered_pair, version):
    report = evaluate_registered_comparison("v2", bootstrap_samples=100, **registered_pair)
    path = tmp_path / "v2" / "promotion_report.json"
    path.write_bytes(b"previous evidence")
    (tmp_path / version / "meta_threshold.txt").write_text("0.75")
    with (
        patch.object(model_registry, "evaluate_registered_comparison", return_value=report),
        pytest.raises(RegistryError, match="changed after registration"),
    ):
        compare_and_record("v2", principal=governance_principal(), **registered_pair)
    assert path.read_bytes() == b"previous evidence"
    assert len(load_registry(registered_pair["registry_path"])["events"]) == 2


def test_external_report_cannot_be_swapped_during_verification(tmp_path, registered_pair):
    report = evaluate_registered_comparison("v2", bootstrap_samples=100, **registered_pair)
    path = tmp_path / "external.json"
    path.write_text(json.dumps(report))

    def swap_file(*args, **kwargs):
        path.write_text(json.dumps(report, indent=2))
        return report

    with (
        patch.object(model_registry, "evaluate_registered_comparison", swap_file),
        pytest.raises(RegistryError, match="changed during evaluation"),
    ):
        record_comparison(path, principal=governance_principal(), **registered_pair)
    assert len(load_registry(registered_pair["registry_path"])["events"]) == 2


def test_changed_report_blocks_promotion_after_cli_comparison(tmp_path, registered_pair):
    identity = governance_principal()
    report = compare_and_record("v2", principal=identity, bootstrap_samples=100, **registered_pair)
    assert report["eligible"]
    path = tmp_path / "v2" / "promotion_report.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RegistryError, match="changed after its governed comparison"):
        promote_candidate(
            "v2", principal=identity, report_path=path,
            rationale="The report bytes must match the governed evidence.", **registered_pair,
        )
    assert load_registry(registered_pair["registry_path"])["champion"] == "v1"


def test_policy_change_requires_fresh_comparison_even_for_registered_passing_report(
    tmp_path, registered_pair, monkeypatch,
):
    from scripts.benchmark_challengers import recorded_comparison

    principal = governance_principal()
    report = compare_and_record("v2", principal=principal, bootstrap_samples=100, **registered_pair)
    assert report["eligible"]
    path = tmp_path / "v2" / "promotion_report.json"
    monkeypatch.setitem(model_registry.PROMOTION_POLICY, "brier_tolerance", .00005)
    with pytest.raises(RegistryError, match="approved promotion policy"):
        promote_candidate(
            "v2", principal=principal, report_path=path,
            rationale="The old report was recorded before the policy changed.", **registered_pair,
        )
    with pytest.raises(RegistryError, match="approved promotion policy"):
        record_comparison(path, principal=principal, **registered_pair)
    with pytest.raises(RegistryError, match="current promotion policy"):
        recorded_comparison(path.parent, load_registry(tmp_path / "registry.json"),
                            report["evaluation_data_sha256"])
    assert load_registry(tmp_path / "registry.json")["champion"] == "v1"
    assert (tmp_path / "latest_version.txt").read_text() == "v1"


def test_training_registration_does_not_silently_replace_champion(tmp_path):
    registry_path = tmp_path / "registry.json"
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version(
        "v1",
        artifacts_dir=tmp_path,
        registry_path=registry_path,
        bootstrap_champion=True,
    )
    registry = register_version(
        "v2",
        artifacts_dir=tmp_path,
        registry_path=registry_path,
    )
    assert registry["champion"] == "v1"
    assert registry["versions"]["v2"]["status"] == "candidate"
    assert (tmp_path / "latest_version.txt").read_text() == "v1"


def test_eligible_candidate_requires_human_promotion_and_supports_rollback(tmp_path, registered_pair):
    report_path = tmp_path / "v2" / "promotion_report.json"
    identity = governance_principal()
    compare_and_record("v2", principal=identity, bootstrap_samples=100, **registered_pair)
    promoted = promote_candidate(
        "v2",
        principal=identity,
        rationale="Candidate passed the documented non-inferiority and capacity gates.",
        report_path=report_path,
        **registered_pair,
    )
    assert promoted["champion"] == "v2"
    assert promoted["versions"]["v1"]["status"] == "archived"
    assert (tmp_path / "latest_version.txt").read_text() == "v2"

    rolled_back = rollback_champion(
        "v1",
        principal=identity,
        rationale="Post-promotion monitoring requires a controlled rollback to the prior model.",
        **registered_pair,
    )
    assert rolled_back["champion"] == "v1"
    assert (tmp_path / "latest_version.txt").read_text() == "v1"
    assert [event["event_type"] for event in rolled_back["events"]] == [
        "version_registered",
        "version_registered",
        "candidate_compared",
        "candidate_promoted",
        "champion_rolled_back",
    ]


def test_artifact_or_registry_tampering_blocks_governance(tmp_path):
    registry_path = tmp_path / "registry.json"
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version(
        "v1",
        artifacts_dir=tmp_path,
        registry_path=registry_path,
        bootstrap_champion=True,
    )
    registry = register_version("v2", artifacts_dir=tmp_path, registry_path=registry_path)
    report_path = tmp_path / "v2" / "promotion_report.json"
    report_path.write_text(json.dumps(eligible_report(registry, "v2", tmp_path)), encoding="utf-8")
    identity = governance_principal()
    record_comparison(
        report_path,
        principal=identity,
        artifacts_dir=tmp_path,
        registry_path=registry_path,
    )
    (tmp_path / "v2" / "meta_threshold.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(RegistryError, match="changed after registration"):
        promote_candidate(
            "v2",
            principal=identity,
            rationale="This promotion must fail because its artifact was modified after evaluation.",
            report_path=report_path,
            artifacts_dir=tmp_path,
            registry_path=registry_path,
        )

    raw = json.loads(registry_path.read_text())
    raw["events"][0]["status"] = "candidate"
    registry_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RegistryError, match="event content was modified"):
        load_registry(registry_path)


def test_governance_domain_rejects_wrong_role_and_fabricated_report(tmp_path):
    registry_path = tmp_path / "registry.json"
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version(
        "v1",
        artifacts_dir=tmp_path,
        registry_path=registry_path,
        bootstrap_champion=True,
    )
    registry = register_version("v2", artifacts_dir=tmp_path, registry_path=registry_path)
    report = eligible_report(registry, "v2", tmp_path)
    report_path = tmp_path / "v2" / "promotion_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(PermissionDenied):
        record_comparison(
            report_path,
            principal=governance_principal(INVESTIGATOR),
            artifacts_dir=tmp_path,
            registry_path=registry_path,
        )

    report["champion_manifest_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RegistryError, match="champion manifest"):
        record_comparison(
            report_path,
            principal=governance_principal(),
            artifacts_dir=tmp_path,
            registry_path=registry_path,
        )

    report["champion_manifest_sha256"] = registry["versions"]["v1"][
        "manifest_sha256"
    ]
    report["champion"]["recall"] = 1.0
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RegistryError, match="gates do not match"):
        record_comparison(
            report_path,
            principal=governance_principal(),
            artifacts_dir=tmp_path,
            registry_path=registry_path,
        )


def test_consistently_forged_metrics_cannot_be_registered(tmp_path):
    registry_path = tmp_path / "registry.json"
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version("v1", artifacts_dir=tmp_path, registry_path=registry_path, bootstrap_champion=True)
    registry = register_version("v2", artifacts_dir=tmp_path, registry_path=registry_path)
    report = eligible_report(registry, "v2", tmp_path)
    report["candidate"]["recall"] = 1.0
    report["candidate"]["pr_auc"] = 1.0
    report_path = tmp_path / "v2" / "promotion_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RegistryError, match="independent holdout"):
        record_comparison(report_path, principal=governance_principal(), artifacts_dir=tmp_path, registry_path=registry_path)
    assert "comparison_report_sha256" not in load_registry(registry_path)["versions"]["v2"]


@pytest.mark.parametrize("field,value", [("status", "champion"), ("comparison_report_sha256", "f" * 64), ("manifest_sha256", "f" * 64)])
def test_materialized_registry_state_cannot_bypass_event_history(tmp_path, field, value):
    registry_path = tmp_path / "registry.json"
    artifact_version(tmp_path, "v1", "champion")
    artifact_version(tmp_path, "v2", "candidate")
    register_version("v1", artifacts_dir=tmp_path, registry_path=registry_path, bootstrap_champion=True)
    registry = register_version("v2", artifacts_dir=tmp_path, registry_path=registry_path)
    registry["versions"]["v2"][field] = value
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(RegistryError):
        load_registry(registry_path)


def test_serving_checks_artifact_integrity_before_deserializing(tmp_path, monkeypatch):
    directory = artifact_version(tmp_path, "v1", "champion")
    register_version("v1", artifacts_dir=tmp_path, registry_path=tmp_path / "registry.json", bootstrap_champion=True)
    (directory / "meta_model.joblib").write_bytes(b"tampered pickle")
    def forbidden_load(path):
        pytest.fail("Tampered pickle reached deserialization")
    monkeypatch.setattr("scripts.inference_engine.joblib_load", forbidden_load)
    for path in (tmp_path, directory):
        with pytest.raises(RegistryError, match="changed after registration"):
            load_models(path)


def test_parallel_registration_preserves_every_version_and_event(tmp_path):
    versions = [f"v{index}" for index in range(8)]
    for version in versions:
        artifact_version(tmp_path, version, version)
    def register(version):
        return register_version(version, artifacts_dir=tmp_path, registry_path=tmp_path / "registry.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(register, versions))
    registry = load_registry(tmp_path / "registry.json")
    assert set(registry["versions"]) == set(versions)
    assert len(registry["events"]) == len(versions)


def test_paired_comparison_passes_identical_candidate_and_rejects_degraded_one():
    rng = np.random.default_rng(7)
    rows = 400
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="3h")
    y = np.zeros(rows, dtype=int)
    y[rng.choice(rows, size=40, replace=False)] = 1
    champion = np.clip(0.1 + y * 0.7 + rng.normal(0, 0.08, rows), 0.001, 0.999)
    common = dict(
        champion_version="v1",
        candidate_version="v2",
        champion_manifest_sha256="a" * 64,
        candidate_manifest_sha256="b" * 64,
        y=y,
        timestamps=timestamps,
        champion_probabilities=champion,
        champion_threshold=0.5,
        candidate_threshold=0.5,
        bootstrap_samples=100,
        max_alerts_per_day=100,
    )
    identical = build_comparison(candidate_probabilities=champion.copy(), **common)
    assert identical["eligible"] is True
    assert identical["paired_pr_auc_delta_ci_95"] == [0.0, 0.0]

    degraded = build_comparison(candidate_probabilities=1 - champion, **common)
    assert degraded["eligible"] is False
    assert degraded["gates"]["paired_pr_auc_noninferiority"] is False


def test_inflating_scores_without_changing_ranking_or_alerts_fails_only_calibration():
    y = np.tile([0] * 99 + [1], 30)
    scores = np.where(y == 1, .7, .01)
    report = build_comparison(
        champion_version="v1", candidate_version="v2", champion_manifest_sha256="a" * 64,
        candidate_manifest_sha256="b" * 64, y=y,
        timestamps=pd.date_range("2026-01-01", periods=len(y), freq="h"),
        champion_probabilities=scores, candidate_probabilities=np.sqrt(scores),
        champion_threshold=.5, candidate_threshold=np.sqrt(.5), bootstrap_samples=100,
    )
    assert report["champion"]["alerts"] == report["candidate"]["alerts"]
    assert report["paired_pr_auc_delta_ci_95"] == [0., 0.]
    assert report["candidate"]["brier"] < report["champion"]["brier"] + .02
    assert not report["eligible"]
    assert [gate for gate, passed in report["gates"].items() if not passed] == ["calibration_noninferiority"]


@pytest.mark.parametrize("baseline,limit", [(0., 0.), (.001, .00105), (.01, .0101)])
def test_brier_gate_uses_stricter_relative_or_absolute_bound(baseline, limit):
    champion = {"brier": baseline, "recall": .7}
    candidate = {"brier": limit, "recall": .7, "alerts_per_day": 10.}
    policy = model_comparison.PROMOTION_POLICY
    assert model_comparison.promotion_gates(champion, candidate, 0., policy)["calibration_noninferiority"]
    candidate["brier"] = limit + 1e-10
    assert not model_comparison.promotion_gates(champion, candidate, 0., policy)["calibration_noninferiority"]


def case(case_id, model_version, status):
    now = "2026-01-01T00:00:00Z"
    return CaseRecord(
        case_id=case_id,
        trans_num=f"txn-{case_id}",
        model_score=0.9,
        threshold=0.8,
        model_version=model_version,
        organization_id="org-a",
        status=status,
        assigned_to="reviewer",
        created_at=now,
        updated_at=now,
        version=3,
    )


def event(case_id, event_type, at):
    return CaseEvent(
        event_id=f"{case_id}-{event_type}",
        case_id=case_id,
        sequence=1,
        event_type=event_type,
        from_status=None,
        to_status="under_review",
        actor="reviewer",
        actor_role="investigator",
        rationale="A sufficiently detailed analyst rationale for operational feedback.",
        metadata={},
        occurred_at=at.isoformat().replace("+00:00", "Z"),
        previous_event_hash="",
        event_hash="hash",
    )


def test_feedback_is_aggregate_and_explicitly_not_training_ground_truth():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cases = [
        case("1", "v1", "rgs_reached"),
        case("2", "v1", "rgs_not_reached"),
        case("3", "v2", "rgs_reached"),
    ]
    histories = {
        item.case_id: [
            event(item.case_id, "review_started", start),
            replace(event(item.case_id, item.status, start), occurred_at=(start + timedelta(hours=2)).isoformat()),
        ]
        for item in cases
    }
    report = build_feedback_report(cases, histories, min_cohort_size=2)
    assert report["training_label_eligible"] is False
    assert report["models"]["v1"]["rgs_reached_rate_among_terminal"] == 0.5
    assert report["models"]["v1"]["median_review_hours"] == 2.0
    assert report["models"]["v2"]["suppressed"] is True
    rendered = json.dumps(report)
    assert "txn-" not in rendered
    assert "case_id" not in rendered


def test_open_cases_do_not_expose_one_completed_review():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cases = [case(str(i), "v1", "under_review") for i in range(4)]
    cases.append(case("4", "v1", "rgs_reached"))
    histories = {"4": [event("4", "review_started", start),
                       event("4", "rgs_reached", start + timedelta(hours=3))]}
    assert build_feedback_report(cases, histories)["models"]["v1"] == {
        "case_count": 5, "minimum_cohort_size": 5, "suppressed": True,
    }


def test_review_duration_needs_enough_valid_matching_timings():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cases = [case(str(i), "v1", "rgs_reached") for i in range(5)]
    histories = {
        item.case_id: [event(item.case_id, "review_started", start),
                       event(item.case_id, "rgs_reached", start + timedelta(hours=3))]
        for item in cases
    }
    histories["1"].pop()
    histories["2"][1] = replace(histories["2"][1], occurred_at="invalid")
    histories["3"][1] = event("3", "rgs_reached", start - timedelta(hours=1))
    histories["4"][1] = event("4", "rgs_not_reached", start)
    model = build_feedback_report(cases, histories, min_cohort_size=2)["models"]["v1"]
    assert model["terminal_dispositions"] == 5
    assert model["rgs_reached_rate_among_terminal"] == 1.0
    assert model["review_hours_suppressed"] and model["median_review_hours"] is None
