# Causal target encoding and prior-only card history

## Why out-of-fold was not enough

The Phase 0 pipeline replaced in-sample target encoding with deterministic random
folds. That prevented a row's own label from entering its feature, but it was not
causal: an early transaction still used labels from later dates in the other four
folds. This made internal training and calibration evidence inconsistent with the
chronological model split.

The model uses **prequential encoding**. For each training row, the category,
state, merchant and global histories include only events with an earlier timestamp.

```text
risk = (prior_level_fraud + m × prior_global_rate)
       / (prior_level_count + m)
```

All transactions at the same timestamp use the same history cutoff. Ordering
transaction IDs would let one transaction's label influence another at the same
instant. Before any label history exists, the configurable cold-start prior is
0.005. Scoring rows use maps frozen from the complete training period. Scoring
labels never update them.

This simulation assumes each label is available immediately after its event time.
A deployment with delayed fraud confirmations would need label availability times.

Implementation: [macros/temporal_target_encoding.sql](../macros/temporal_target_encoding.sql).

## Card-history features

`card_txn_cnt`, `card_mean_amt`, and `card_std_amt` now use transactions from the
strictly preceding 90 days. The bounded window matters for two reasons:

1. It excludes the current transaction and all future activity.
2. It prevents a lifetime count from growing mechanically with calendar time.

An initial cumulative implementation was causal but failed the drift gate:
`card_txn_cnt` moved from a mean of 908.9 in training to 2,110.2 in development
(PSI 4.98). The 90-day definition reduced that to 285.7 versus 330.2 (PSI 0.1705,
moderate); card mean and standard deviation are stable.

Amount z-scores remain neutral until five prior transactions exist. Two observations
are mathematically sufficient for a sample standard deviation but too unstable to
present as meaningful investigation evidence.

The 24-hour and 7-day velocity windows also end one microsecond before the current
timestamp, so their minimum is zero rather than one.

## Serving-equivalent drift references

Training rows receive their historical prequential encoding while scoring rows
receive a frozen full-training map. Directly comparing those columns would measure
construction differences. The mart retains monitoring-only `*_risk_serving`
columns with the values each row would receive from the frozen map. The drift
query also calculates `amt_x_catRisk` as `amt * category_risk_serving` in both
windows. Training still uses `amt * category_risk` and excludes the monitoring
columns.

The historical [drift report](../reports/drift.json) recorded zero significant,
one moderate and 18 stable features. It predates the interaction correction and
the exclusion of same-timestamp labels.

## Verification

- `assert_target_encodings_are_temporal.sql` independently reconstructs all three
  training encodings from earlier labels and compares every value.
- `assert_model_inputs_are_finite.sql` checks the stored interaction against the
  model's category risk and verifies scoring risks match the frozen references.
- `assert_card_history_is_prior_only.sql` independently reconstructs the 90-day
  prior count and verifies first-event velocity is zero.
- `test_temporal_feature_contract.py` changes a label in a group of simultaneous
  transactions and verifies that only a later transaction's encodings change.
  `test_drift.py` runs the drift command against a temporary mart where the
  historical and frozen category risks differ.

The historical full mart passed all 15 dbt tests over 1,852,394 rows.

## Evaluation consequence

Release 0.8.0 freezes categorical maps for blend, calibration and rolling-validation
windows using only their earlier fitting history. Previously the prequential mart
columns could update from labels inside those evaluation windows. The figures below
are historical Phase 1 measurements, not measurements of this revised protocol.
The 17 current dbt tests run on the fixture in CI; the historical full-mart result
above refers to the 15 tests that existed then.

After causal reconstruction and bounded card history, the final ensemble achieves
PR AUC 0.7766 on the development window and 0.6711 on the prospectively locked tail.
The gap is disclosed rather than averaged away. The locked tail is not historically
pristine because older project revisions reported aggregate metrics over the entire
public test file; a genuinely external dataset is still required.
