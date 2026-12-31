# Phase 6 model governance and operational feedback

Phase 6 changes model training from deployment-by-side-effect into an explicit local
champion/challenger workflow. It demonstrates controls expected around a model; it is
not a managed registry, an independent validation process, or a production rollout.

## Lifecycle

1. `train_models.py` writes a complete versioned artifact directory.
2. Every required artifact is SHA-256 manifested and registered. In an empty store the
   first version bootstraps the champion; otherwise the new version is a candidate and
   `latest_version.txt` is unchanged.
3. `model_ops.py compare` calls `compare_and_record` in the registry. It scores each
   model once on the same chronological `development_holdout` and runs one paired
   bootstrap. The final evaluation tail stays locked.
4. The registry writes `promotion_report.json` in the candidate directory and records
   the SHA-256 digest of those exact bytes and the eligibility decision in one
   `candidate_compared` event.
5. `model_ops.py promote` requires the model-governance role, an identified actor, a
   meaningful rationale, a still-current champion, unchanged candidate artifacts, and
   the exact passing report recorded in step 4.
6. The serving pointer changes atomically. A registry/pointer mismatch causes serving
   to fail closed. The previous champion becomes an archived rollback target.
7. `model_ops.py rollback` requires the same authority and rationale and verifies the
   archived artifact manifest before restoring it.

Training never promotes an established candidate automatically.

## Reproducing the single-model experiment

Use the same Python environment, raw training CSV and dbt feature mart throughout.
Start from the serving ensemble. For a new workspace, run the normal `dbt run`
and `python -m scripts.train_models` workflow first. A fresh fit is a new baseline.
If an older store has a serving pointer but no registry, challenger training
registers the exact pointed-to files as the champion and leaves the pointer intact.

These PowerShell commands use the local development reviewer. Replace the two
version strings with the IDs printed by training.

```powershell
$env:AEGIS_TRAINING_JOBS = '5'
python -m scripts.train_challengers
$xgb = '<registered XGBoost version>'
$forest = '<registered Model 4 version>'
$env:AEGIS_SECURITY_MODE = 'development'
$env:AEGIS_DEV_ROLES = 'model_governance_reviewer'
$env:AEGIS_DEV_SUBJECT = 'local-benchmark'
python -m scripts.model_ops compare --candidate $xgb
python -m scripts.model_ops compare --candidate $forest
python -m scripts.benchmark_challengers --candidates $xgb $forest --runs 7
python -m scripts.model_ops status
```

Use `--family xgboost` or `--family model_4` to train just one.
`--fast` reduces tree counts for synthetic fixtures. Use a separate output path
such as `--output .demo/benchmark.json` for fixture benchmarks.

Both candidates use the same 18 features and chronological 70/15/15 split.
Equal timestamps stay together. The first window fits the classifier. Target
encodings for each later training window use labels from preceding windows only.
The middle window fits a logistic sigmoid on clipped log odds and a monotone
isotonic map on raw scores. The earlier two thirds fit both maps. The later
third selects the lower Brier score, with ties going to Platt. The selected
map is refitted on the whole middle window. A separate final window chooses
the highest-F1 cutoff with alerts at or above it. No development labels enter
these choices. The report also shows how raw scores ranked before calibration.

The standalone bundle has three manifested files. `detector.joblib` contains
the classifier, preprocessing, ordered feature contract and calibrator.
`meta_threshold.txt` and `training_metrics.json` carry the cutoff and training
evidence. Seven-file ensemble versions remain loadable. The loader rejects
mixed bundles and verifies registered versions before deserialization.

The benchmark checks each comparison against its registered digest, model
manifests, current champion and ordered development data. It also checks the
training fingerprints and split boundaries across candidates. For timing it sets
`n_jobs=1` on in-memory estimators, warms up once and scores the same first 5,000
ordered rows seven times. Loading artifacts and reading the database are excluded.
This changes no files in the registry. The summary cannot authorize promotion.
The dashboard omits the research panel when the recorded versions or comparison
digests differ from the published report.

## Registering the 85% XGBoost candidate

This follow-up uses the same 18 features and XGBoost settings as the earlier
experiment. Use the existing champion and feature mart. In PowerShell, replace
the version placeholder with the new ID printed by the training command.

```powershell
$env:AEGIS_TRAINING_JOBS = '5'
python -m scripts.train_challengers --xgboost-85
$candidate = '<registered version ending in _xgboost85>'
$env:AEGIS_SECURITY_MODE = 'development'
$env:AEGIS_DEV_ROLES = 'model_governance_reviewer'
$env:AEGIS_DEV_SUBJECT = 'local-benchmark'
python -m scripts.model_ops compare --candidate $candidate
python -m scripts.model_ops status
```

The first 85% of the training rows fit the classifier. The next 7.5% fit
a prespecified Platt sigmoid. The final 7.5% select the highest-F1 cutoff
whose alerts fit the review budget. The budget is ten times the inclusive
calendar span in days, rounded down to a whole number of alerts. All rows
with scores equal to the cutoff count toward that budget. If no nonempty
set fits, training stops before registration. Timestamps stay together at
both boundaries and each window's encodings use strictly earlier labels.

The model stores its cutoff and training-window workload in
`training_metrics.json`. The comparison checks the same cutoff against the
development workload independently. A fixed cutoff cannot guarantee future
volume. The ten-alert rule limits the average over a window, so a single
day may have more than ten alerts. This candidate has a different training
window from the earlier pair and gets its own comparison report.

## Comparison policy

The default comparison uses a paired calendar-day bootstrap because both models score
the same rows and transaction behavior varies by day. Candidate minus champion PR AUC
must have a 95% interval lower bound of at least `-0.01`. Candidate recall may
fall by at most two percentage points. Volume must average at most ten alerts
per calendar day.

The candidate Brier score must be at most
`champion_brier + min(0.0001, 0.05 * champion_brier)`.
The relative limit scales with the small errors on this rare-event dataset.
The absolute cap limits deterioration on higher-error datasets. A perfect
baseline permits no increase. For the saved ensemble, the new ceiling is
about 0.002079 compared with the previous 0.021980. These are demonstration
limits. Brier measures overall squared probability error, so reviewers should
also examine reliability among flagged transactions.

New comparisons, report imports and promotions enforce the same policy.
A previously recorded passing report under a different policy remains part
of the audit history. Re-run `model_ops compare` before promotion or generating
a new benchmark. Changing policy never modifies the serving pointer.

Each of 500 seeded draws samples whole observed days with replacement. Rows
receive the multiplicity of their sampled day. Average precision is evaluated
after grouping all ties at each score, including isotonic plateaus. The
per-day rate uses the inclusive calendar span, including days with no events.
The recorded diagnostics include ROC AUC, ten equal-width reliability bins,
mean alert score minus observed fraud frequency and flagged fraud amount.
Dollar coverage counts labeled transaction amounts and makes no assumption
about loss recovery. These diagnostics do not change the four gates.

Passing means “eligible for human consideration,” not “better,” “production ready,” or
“externally validated.” The locked tail is not repeatedly consulted for promotion.

## Roles and audit trail

Only `model_governance_reviewer` has compare, promote, rollback, and operational-
feedback export permissions. Investigator and RGS-review roles cannot promote models.
Local development identities remain self-attested; Clerk or another verified provider
must supply the role in production.

Authorization is enforced inside the registry domain functions, not only by the CLI.
Every comparison registration, promotion, and rollback receives a
`SecurityPrincipal` and checks its named permission, so importing the Python module
does not bypass the role boundary.

Registry events are hash-chained and include artifact/report digests, actor, rationale,
and previous champion. This detects ordinary modification but is not a signature or an
external trust anchor; a privileged filesystem owner could rewrite both content and
hashes. Production needs a managed registry and independently retained audit logs.

The registry verifies model hashes before deserialization. Scoring and bootstrapping
run outside the registry write lock. The report includes a digest of the evaluation
data and the bootstrap sample count. Under the lock, the registry reloads its event
history and checks the current champion, candidate status, both artifact manifests,
evaluation role, policy, finite gate inputs and derived gates. If a model changes
during evaluation, the comparison stops before replacing the report. Run `compare`
again against the current versions.

Use `compare_and_record` for new comparisons. Parallel forest scoring can differ
slightly between runs, so the CLI publishes the registry's own evaluation directly.
The separate Python function `record_comparison(path, ...)` accepts external reports
only after independently scoring the registered models and matching the complete
report. It also rejects a file changed during evaluation.

Promotion rechecks both models and requires the exact registered report. It also
recomputes the development holdout fingerprint from transaction IDs, timestamps,
scored inputs and outcomes. A changed or unavailable holdout blocks promotion
before either the serving pointer or registry changes. Restore access to the
mart and run `compare` again if its contents changed. This check reads only the
development role and does not repeat scoring or the bootstrap.

Each file is replaced atomically. If a crash leaves a new report without its registry event,
promotion rejects the mismatched digest and the reviewer can rerun `compare`.
A crash between serving pointer and registry writes leaves serving disabled until
the two are recovered consistently.

## Analyst feedback semantics

`operational_feedback.py` aggregates case volume, terminal RGS outcomes, reached rate,
and median review duration by model version within the caller's organization.
By default only case volume is shown until five cases have a terminal disposition.
Review duration has its own five-case minimum. Only completed cases with a valid
start time and matching decision at or after that time contribute. Otherwise
`median_review_hours` is null and `review_hours_suppressed` is true when the
outcome summary is visible. No transaction or case identifiers are exported.

The report declares `training_label_eligible: false`. Human RGS disposition is not the
synthetic card-fraud target. Cases are selected by the model threshold, analysts use
context absent from the feature mart, and only alerts receive review. Directly training
on these outcomes would conflate regulatory judgment with fraud and introduce severe
selection bias. A future learning loop requires separately governed outcome labels,
sampling of non-alerts, label-quality review, temporal delay handling, and bias checks.

## Remaining production work

This phase has no shadow scoring, canary traffic, online performance telemetry,
automatic rollback, distributed registry locking, signed attestations, independent
validation approval, production feature snapshots, or recovery drill. Those controls,
plus Clerk and managed persistence, are required before operational exposure.
