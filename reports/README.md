# Evaluation reports

## 85% XGBoost follow-up

[`xgboost_85_comparison.json`](xgboost_85_comparison.json) records the
development comparison for the separately registered Platt-calibrated
candidate. The [training and comparison steps](../docs/model-governance.md#registering-the-85-xgboost-candidate)
explain the cutoff selection and the tighter Brier limits. The registry
holds the authoritative copy and its SHA-256 digest.

## Original paired development experiment

[`challenger_benchmark.json`](challenger_benchmark.json) compares the saved
ensemble and two newly fitted single detectors on the same development rows.
It includes version and data fingerprints, calibration selection results,
raw and calibrated ranking, calibration bins, queue volume, fraud amounts,
paired comparison gates, warm batch timing and registered artifact sizes.
An alert-region gap is the average score minus the fraction of flagged
transactions labeled as fraud. A positive gap means overestimation.

Follow the [reproduction steps](../docs/model-governance.md#reproducing-the-single-model-experiment).
The local registry holds the exact promotion reports. The published summary
contains aggregates only. Model binaries and transaction records stay local.
The experiment did not score the locked tail.

The summary displays the baseline from the first comparison (XGBoost in
this run). Both comparisons produced identical champion operating metrics,
ranking and calibration summaries. Parallel tree summation changed some
per-bin score means and gaps by less than 1e-15. Each candidate's comparison
retains its original registered digest and paired interval. These reports
use the earlier Brier tolerance. Their eligibility decisions are historical.

## Historical results

The three reports below preserve historical Phase 1 measurements. The September 2026
audit tightened internal encoding/validation boundaries and corrected exposure and
capacity calculations. No research metrics were regenerated during that audit, and
the locked tail was not reopened. Do not claim these numbers describe a model newly
trained with release 0.8.0. New measurements must carry their own model/data provenance.

Machine-readable reports in this directory are generated from the causal Phase 1
feature mart. They are evidence for reproducibility, not claims of external validity.

- `rolling_validation.json`: expanding-window validation over `fraudTrain.csv`.
- `development_evaluation.json`: full decision-focused report on the development window.
- `locked_evaluation.json`: one-time Phase 1 result on the prospectively locked tail.

The locked tail is not historically pristine because pre-Phase-1 versions reported
aggregate results over all of `fraudTest.csv`. Every report retains that caveat.
