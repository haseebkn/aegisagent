"""Temporal controls and scoring contracts for the single-detector experiment."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from scripts.config import FEAT_M4
from scripts.inference_engine import SCORED_FEATURES, component_scores, run_inference
from scripts.model_comparison import development_diagnostics, paired_day_block_pr_auc_delta
from scripts.single_model import METHODS, _fit_calibrator, calibrate, select_calibrator
from scripts.train_challengers import choose_threshold, fit_detector, fitting_windows, load_windows


def training_rows():
    n = 600
    frame = pd.DataFrame({name: np.zeros(n) for name in SCORED_FEATURES})
    frame["trans_num"] = [f"row{i}" for i in range(n)]
    frame["trans_date_trans_time"] = pd.date_range("2020-01-01", periods=n, freq="h")
    frame["is_fraud"] = (np.arange(n) % 6 == 0).astype(int)
    frame["amt"] = 1 + frame.is_fraud * 100
    frame["category"], frame["merchant"], frame["state"] = "cat", "shop", "state"
    return frame


def test_training_query_excludes_locked_data_and_rejects_overlap(tmp_path):
    train = training_rows()
    train["dataset_split"] = "train"
    train["evaluation_role"] = "model_development"
    train[["trans_num", "category", "state", "merchant"]].to_csv(
        tmp_path / "fraudTrain.csv", index=False,
    )
    development = train.iloc[:30].copy()
    development["trans_date_trans_time"] += pd.Timedelta(days=30)
    development["trans_num"] = "dev-" + development.trans_num
    development["dataset_split"] = "test"
    development["evaluation_role"] = "development_holdout"
    locked = development.iloc[:1].copy()
    locked["evaluation_role"] = "locked_evaluation"
    locked["amt"] = -1  # would fail validation if the locked row entered either window
    database = tmp_path / "mart.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("""CREATE TABLE fct_fraud_features AS SELECT * FROM train
                       UNION ALL SELECT * FROM development UNION ALL SELECT * FROM locked""")
    base, holdout = load_windows(database, tmp_path)
    assert len(base) == 600 and len(holdout) == 30
    with duckdb.connect(str(database)) as con:
        con.execute("""UPDATE fct_fraud_features SET trans_date_trans_time = '2020-01-01'
                       WHERE evaluation_role = 'development_holdout'""")
    with pytest.raises(ValueError, match="without overlap"):
        load_windows(database, tmp_path)


def test_challengers_freeze_label_encodings_at_each_boundary():
    train = training_rows()
    base, middle, final = fitting_windows(train)
    assert [len(base), len(middle), len(final)] == [420, 90, 90]
    train.loc[middle.index, "is_fraud"] = 1 - middle.is_fraud
    train.loc[final.index, "is_fraud"] = 1 - final.is_fraud
    _, new_middle, new_final = fitting_windows(train)
    keys = ["merchant_risk", "category_risk", "state_risk", "amt_x_catRisk"]
    pd.testing.assert_frame_equal(middle[keys], new_middle[keys])
    np.testing.assert_allclose(new_final.merchant_risk, train.is_fraud.iloc[:510].mean())
    assert not np.allclose(new_final.merchant_risk, final.merchant_risk)
    np.testing.assert_allclose(new_final.amt_x_catRisk, new_final.category_risk * new_final.amt)


def test_xgboost_85_prespecifies_platt_and_reserves_a_separate_capacity_window():
    train = training_rows()
    windows = fitting_windows(train, xgboost_85=True)
    base, calibration, threshold = windows
    assert [len(frame) for frame in windows] == [510, 45, 45]
    assert base.trans_date_trans_time.max() < calibration.trans_date_trans_time.min()
    assert calibration.trans_date_trans_time.max() < threshold.trans_date_trans_time.min()
    model, evidence = fit_detector("xgboost", windows, jobs=1, fast=True, xgboost_85=True)
    assert model.method == "platt" and model.estimator.n_features_in_ == 18
    assert evidence["calibration"] == {"method": "platt", "selection": "prespecified", "fit_rows": 45}
    assert evidence["recipe"] == "xgboost_85_platt"
    reference = _fit_calibrator("platt", model.raw_scores(calibration), calibration.is_fraud)
    np.testing.assert_allclose(model.predict(threshold), calibrate(reference, model.raw_scores(threshold)))
    window = evidence["threshold_window"]
    assert window["calendar_days"] == 2 and window["max_alerts"] == 20
    assert window["alerts_per_day"] <= 10
    assert (evidence["optimal_threshold"], evidence["threshold_f1"]) == choose_threshold(
        threshold.is_fraud, model.predict(threshold), max_alerts=20,
    )
    with pytest.raises(ValueError, match="specific to XGBoost"):
        fit_detector("model_4", windows, jobs=1, fast=True, xgboost_85=True)


def test_capacity_constrained_f1_respects_ties_and_never_splits_a_score_group():
    y = [1, 1, 1, 1, 0]
    scores = [.95, .85, .75, .75, .10]
    assert choose_threshold(y, scores) == (.75, 1.0)
    cutoff, f1 = choose_threshold(y, scores, max_alerts=3)
    assert cutoff == .85 and f1 == pytest.approx(2/3)
    assert choose_threshold(y, scores, max_alerts=4) == (.75, 1.0)
    with pytest.raises(ValueError, match="splitting tied scores"):
        choose_threshold(y, [.8] * len(y), max_alerts=3)
    with pytest.raises(ValueError, match="budget"):
        choose_threshold(y, scores, max_alerts=0)


def test_calibration_selection_uses_only_earlier_rows_and_respects_timestamp_peers():
    scores = np.array([0, .05, .15, .8, .9, .4, .6, .7, .05, .75, .8, 1])
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1])
    times = pd.date_range("2020-01-01", periods=len(labels), freq="h").to_numpy()
    times[7] = times[8]
    fitted, evidence = select_calibrator(scores, labels, times)
    assert (evidence["fit_rows"], evidence["selection_rows"]) == (7, 5)
    assert evidence["fit_end"] < evidence["selection_start"]
    errors = {}
    for method in METHODS:
        model = _fit_calibrator(method, scores[:7], labels[:7])
        predictions = calibrate(model, scores[7:])
        errors[method] = np.mean((predictions - labels[7:]) ** 2)
        assert evidence["validation"][method]["brier"] == pytest.approx(errors[method])
    selected = min(errors, key=errors.get)
    assert evidence["method"] == selected
    refit = _fit_calibrator(selected, scores, labels)
    np.testing.assert_allclose(calibrate(fitted, scores), calibrate(refit, scores))
    with pytest.raises(ValueError, match="chronological"):
        select_calibrator(scores, labels, times[::-1])
    with pytest.raises(ValueError, match="both classes"):
        select_calibrator(scores, np.zeros_like(labels), times)


@pytest.mark.parametrize("family", ["xgboost", "model_4"])
def test_single_detector_trains_on_all_features_without_fabricating_votes(family):
    data = training_rows()
    windows = fitting_windows(data)
    model, metrics = fit_detector(family, windows, jobs=1, fast=True)
    assert model.estimator.n_features_in_ == len(FEAT_M4) == 18
    assert metrics["calibration"]["method"] == model.method
    assert set(metrics["calibration"]["validation"]) == {"raw", "platt", "isotonic"}
    cutoff = metrics["optimal_threshold"]
    threshold = windows[-1]
    assert (cutoff, metrics["threshold_f1"]) == choose_threshold(
        threshold.is_fraud, model.predict(threshold),
    )
    scores, m2, m3, m4, flags = run_inference(data, model, cutoff)
    minimal = data[["trans_num", *FEAT_M4]]
    np.testing.assert_allclose(run_inference(minimal, model, threshold=cutoff)[0], scores)
    assert component_scores(0, m2, m3, m4) == (None, None, None)
    np.testing.assert_array_equal(flags, scores >= cutoff)
    assert flags.any() and not flags.all()
    model.features = tuple(reversed(FEAT_M4))
    with pytest.raises(ValueError, match="feature contract"):
        run_inference(data, model, cutoff)


def test_dollar_coverage_and_alert_region_include_threshold_ties():
    metrics = development_diagnostics([0, 1, 1, 0], [.8, .8, .2, .1], .8, [700, 9, 1, 5])
    assert metrics["fraud_amount_total"] == 10
    assert metrics["fraud_amount_captured"] == 9
    assert metrics["fraud_amount_recall"] == .9
    assert metrics["alert_region"]["gap"] == pytest.approx(.3)
    assert sum(row["count"] for row in metrics["reliability_uniform"]) == 4
    none = development_diagnostics([1, 0], [.1, .2], .8, [0, 5])
    assert none["alert_region"] is None and none["fraud_amount_recall"] is None


def test_weighted_paired_bootstrap_matches_explicit_resampling_with_ties():
    days = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    times = pd.Timestamp("2026-01-01") + pd.to_timedelta(days, unit="D")
    labels = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1])
    first = np.array([.1, .2, .1, .1, .7, .8, .7, .4, .2])
    second = np.array([.2, .4, .2, .1, .6, .3, .3, .6, .6])
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(100):
        sampled = rng.choice(3, size=3, replace=True)
        idx = np.concatenate([np.flatnonzero(days == d) for d in sampled])
        if np.unique(labels[idx]).size == 2:
            deltas.append(average_precision_score(labels[idx], second[idx])
                          - average_precision_score(labels[idx], first[idx]))
    assert 20 < len(deltas) < 100
    actual = paired_day_block_pr_auc_delta(labels, first, second, times, samples=100)
    np.testing.assert_allclose(actual, np.quantile(deltas, [.025, .975]), atol=1e-14)
