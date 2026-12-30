# AegisAgent: Fraud Detection & Investigation Narrative Drafting

[![CI](https://github.com/haseebkn/aegisagent/actions/workflows/ci.yml/badge.svg)](https://github.com/haseebkn/aegisagent/actions/workflows/ci.yml)

AegisAgent scores historical card transactions with a stacked ML ensemble, creates
investigation alerts, and can draft a grounded 5W+H narrative for human review. It is
a portfolio/research project built on a public synthetic dataset—not a production
fraud platform, an AML decision engine, or a FINTRAC filing system. A model alert is
not a reasonable-grounds-to-suspect (RGS) determination. See
[Regulatory scope](docs/regulatory-scope.md), [MODEL_CARD.md](MODEL_CARD.md), and
[Scope & limitations](#scope--limitations).

The models originate from a Master of Data Science (MDSc) capstone (*Feature-Enhanced Machine Learning Models
for Credit Card Fraud Detection*, Memorial University of Newfoundland); this repo is
the data-engineering, serving and reporting layer built around them.

## Start here

For hiring reviewers: [portfolio overview and interview walkthrough](docs/portfolio.md),
[audit findings and fixes](docs/audit-2026-09.md), and [model card](MODEL_CARD.md).
The project demonstrates temporal feature engineering, model validation, case workflow
design, authorization, evidence integrity, and controlled model promotion.

Run the complete synthetic demo after installing dependencies:

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.demo --serve
```

This creates 14,500 fixture transactions in a new `.demo/run-*` directory, builds the
real dbt feature mart, trains a small model bundle, verifies inference and case/evidence
integrity, runs the drift gate, then starts the dashboard at `http://127.0.0.1:8502`.
Use `--port PORT` or `AEGIS_DASHBOARD_PORT` to choose another dashboard port.
Omit `--serve` for automated verification. No dataset download or cloud credentials
are needed. Fixture scores verify software behavior; they are not research results.
Python 3.11 is the CI/container reference environment.

## Watch the walkthrough (2:17)

Real application footage with Remotion graphics: model-scored alerts, case review,
and evidence verification, using public synthetic transactions. Recorded from the
[portfolio development build](https://github.com/haseebkn/aegisagent/pull/6);
that application update is separate from this video publication. Historical model
metrics are not a fresh training run. Cloud integrations were not exercised, and
this demonstration is not evidence of production readiness or regulatory compliance.

https://github.com/user-attachments/assets/bf3461e3-96d8-4d42-baf9-cb2939137cc1

<details>
<summary>Linked thumbnail and text alternatives</summary>

[![Watch the AegisAgent portfolio walkthrough (2 minutes 17 seconds)](docs/media/aegisagent-walkthrough-thumbnail.png)](https://github.com/haseebkn/aegisagent/issues/7)

[Read the transcript](docs/media/aegisagent-walkthrough-transcript.txt) ·
[Download captions](docs/media/aegisagent-walkthrough.srt)

</details>

---

## Historical temporal evaluation

These are retained Phase 1 measurements, not results regenerated for release 0.8.0.
The September audit tightened internal validation by freezing label encodings at each
fit boundary and corrected exposure/capacity calculations. The checked-in reports
remain historical evidence; they must be regenerated on development data after a
governed retraining before describing the revised training pipeline's performance.
The locked tail was not reopened during this audit.

Phase 1 divides `fraudTest.csv` chronologically: the first 75% is the development
holdout and the final 25% is a prospectively locked evaluation tail. The tail is not
historically pristine—older revisions reported aggregate metrics over the entire
file—so it is stronger evidence than another tuning split, but not an external test.

| Metric | Development | Locked tail |
|---|---:|---:|
| Rows / frauds | 416,789 / 1,891 | 138,930 / 254 |
| **Ensemble PR AUC** | **0.7766** | **0.6711** |
| Day-block 95% CI | 0.7511–0.8020 | 0.5847–0.7630 |
| ROC AUC | 0.9905 | 0.9882 |
| Precision at 0.7868 | 85.9% | 78.0% |
| Recall at 0.7868 | 62.3% | 55.9% |
| Alerts/day | 8.5 | 6.1 |

**PR AUC is the headline number.** The locked-window degradation is not hidden by
averaging it into development performance. Three expanding-window validations score
0.7655, 0.7215, and 0.8373 PR AUC (mean 0.7748), demonstrating meaningful temporal
variation. A simple six-feature logistic baseline reaches only 0.3140 development
and 0.1636 locked-tail PR AUC. Full machine-readable evidence is in
[`reports/`](reports/).

The original raw Model 4 ranked ahead of the ensemble on both windows
(PR AUC 0.7835 and 0.6825). The ensemble had lower aggregate development ECE
(0.00082 vs 0.00291), yet overestimated fraud frequency among alerts.
The [model card](MODEL_CARD.md#the-ensemble-does-not-win-on-ranking) separates
that historical comparison from the calibrated challengers below.

## Calibrated challengers

### Follow-up with 85% XGBoost

The [registered XGBoost follow-up](reports/xgboost_85_comparison.json) uses
85% of training rows to fit the classifier. Two separate 7.5% windows fit
Platt scaling and select a cutoff within the review budget. It reached
0.8251 PR AUC and 94.22% precision at 7.27 alerts/day. **Recall fell short**
at 59.44% against the required 60.35%. The candidate remains registered and
the saved ensemble continues serving. See the [model card](MODEL_CARD.md#follow-up-with-85-xgboost)
and [registration steps](docs/model-governance.md#registering-the-85-xgboost-candidate).

### Original paired experiment

The [development benchmark](reports/challenger_benchmark.json) scores the saved
ensemble, an 18-feature XGBoost classifier and a standalone Model 4 forest on
the same 416,789 transactions. Both new models use a separate calibration window
and threshold window. The serving ensemble stays in place pending human approval.
No challenger was evaluated on the locked tail.

**Standalone Model 4 passed the four checks in effect at the time.** With Platt scaling
it scored 0.7830 PR AUC and 0.001838 Brier, compared with 0.7766 and 0.001980
for the ensemble. It used 74% less storage and took 46% less time per local
batch. It flagged four fewer frauds and $670.04 less fraud across 164 days.

Isotonic XGBoost had the lowest Brier score in this three-model comparison (0.001830)
but missed the paired ranking requirement. Its raw scores performed better
on development data than the calibration method selected on earlier rows.
The [model card](MODEL_CARD.md#development-results) covers that reversal,
the paired intervals and calibration among alerts.

See the [reproduction commands](docs/model-governance.md#reproducing-the-single-model-experiment)
for training, paired comparisons and local timing. The dashboard shows the
matching research results alongside the active model. The original comparisons
predate the tighter Brier limits and must be rerun before promotion.

---

## How it works

```
fraudTrain.csv ─┐
                ├─► dbt + DuckDB ──► feature mart ──► governed detector ──► alert threshold
fraudTest.csv  ─┘                                                        │
                                                                         ▼
                                            alert case ──► human review ──► RGS disposition
                                                               │                  │
                                                               ▼                  ▼
                                                    optional 5W+H draft   reporting workflow
                                                    (not a filing)         (out of scope)
```

**Feature layer (dbt → DuckDB).** Staging views read the raw CSVs; intermediate
models derive Haversine distance from home, cyclical hour encodings, **prequential
smoothed** category / state / merchant target encodings, prior-only 90-day card
statistics, and strictly preceding 24h/7d transaction velocity. The mart
`fct_fraud_features` is the single
contract the models consume. Intermediates are views by measurement, not by default —
materializing them is 33% slower ([docs/materialization.md](docs/materialization.md)).

**Model layer.** Three base learners (geographic RF, category XGBoost, velocity RF)
feed a logistic-regression meta-learner. Model fitting uses a chronological 70% base /
15% blend / 15% threshold-selection split within `fraudTrain.csv`. All model inputs
exclude current/future events: target encodings use earlier labels only, card histories
use the prior 90 days, and velocity excludes the current event. `fraudTest.csv` was
historically inspected, so even the prospectively locked tail is not described as a
pristine independent test. The synthetic dataset has no label-arrival timestamps;
availability of earlier fraud labels is an explicit simulation assumption. Release
0.8.0 freezes label maps before blend, calibration, and rolling-validation windows.

**Human-review layer.** A threshold-breaching transaction can create one persisted
case. The enforced workflow is `alert_open → under_review → rgs_not_reached /
rgs_reached`; assignment and disposition require identified actors and rationales.
Phase 4A places every operation behind a deny-by-default permission policy, scopes
cases by organization, and allows only the `authorized_rgs_reviewer` role to record a
terminal RGS decision. Identity metadata is committed to local case history with
optimistic concurrency protection. The local provider is development-only and
production fails closed until Clerk is integrated. No state represents filing or submission. See
[docs/human-review-workflow.md](docs/human-review-workflow.md).

**Service layer.** Phase 5 exposes the case domain through a versioned FastAPI boundary.
Identity resolution is injected per request, route handlers delegate authorization to
the same domain policy used by Streamlit and the CLI, and stale writes return an
explicit conflict. Liveness is public; readiness fails in production until a verified
identity adapter is installed. HTTP alert creation requires the dedicated
`alert_ingestor` service role, so interactive investigators cannot submit arbitrary
scores as verified model output. There is deliberately no filing/submission endpoint.
See [docs/service-architecture.md](docs/service-architecture.md).

**Model-governance layer.** Phase 6 stops training from silently replacing the served
model. New artifacts are hash-registered as challengers, compared with the champion on
the same chronological development holdout using a paired day-block bootstrap, and
checked for ranking, recall, calibration, and alert-capacity non-inferiority. Promotion
requires a `model_governance_reviewer`, a rationale, an unchanged champion and
candidate manifest, and a policy-and-metric-validated passing report; rollback is
equally explicit and audited. Authorization is enforced in the registry domain as well
as the CLI. See
[docs/model-governance.md](docs/model-governance.md).

**Narrative layer.** Narrative drafting is available only while a case is under human
review. The threshold creates an investigation alert, not an RGS determination or
filing obligation. Eligible alerts can be sent to AWS
Bedrock (Claude Haiku 4.5) with a 5W+H drafting prompt. A retry loop enforces
**factual grounding**—every quantity in the
narrative must trace to the payload, and claims about data the pipeline never
supplied (prior transactions, travel times, device telemetry, linked accounts) are
rejected. Narratives that still fail are quarantined for review rather than
discarded. Phase 3 atomically preserves both drafts and quarantines as content-addressed,
SHA-256 evidence linked to the active case. Optional S3 archival is considered verified
only when the response includes the requested checksum and an object VersionId; failed
attempts remain visible and make integrity verification fail. See
[docs/evidence-integrity.md](docs/evidence-integrity.md). Passing drafts remain drafts:
the project does not collect the complete
Schedule 1 data, implement approval, or submit anything to FINTRAC. Phase 4A builds
the Bedrock request from a strict allowlist: PANs are masked, and names, demographics,
occupation, address/postal data, and exact customer/merchant coordinates are excluded.
This is minimization, not anonymization. The
reasoning behind this control, and why the previous hedging-word blacklist was wrong
in both directions, is in [docs/str-narrative-design.md](docs/str-narrative-design.md).

---

## Setup

**Prerequisites:** Python 3.11+, Docker (optional), AWS credentials with Bedrock
access (only for optional narrative drafting).

```bash
git clone https://github.com/haseebkn/aegisagent.git
cd aegisagent
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `fraudTrain.csv` and `fraudTest.csv` from the
[Kaggle Credit Card Transactions Fraud Detection dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
into the repo root, then:

```bash
dbt run --profiles-dir .
dbt test --profiles-dir .
python scripts/train_models.py
streamlit run app.py
```

To run the Phase 5 case API locally with the explicitly development-only identity:

```bash
AEGIS_SECURITY_MODE=development uvicorn service:app --host 127.0.0.1 --port 8002 --reload
# Windows PowerShell: $env:AEGIS_SECURITY_MODE='development'; uvicorn service:app --host 127.0.0.1 --port 8002 --reload
```

OpenAPI is available at `http://127.0.0.1:8002/docs`. Docker Compose starts the API on
port 8002 and the dashboard on port 8502. Do not place them on a public network: production
readiness intentionally fails until the later Clerk adapter verifies every request.

To run both alongside other projects:

```bash
docker compose up --build -d
```

The dashboard is at `http://127.0.0.1:8502`; API documentation is at
`http://127.0.0.1:8002/docs`. Both use the same image and case store. Compose mounts
the feature database and `fraudTest.csv` read-only, resolving description paths in
the container instead of using Windows paths embedded in saved dbt views. Existing
model artifacts, the feature database, and `fraudTest.csv` must be present before
starting. Set `AEGIS_API_PORT` and `AEGIS_DASHBOARD_PORT` in `.env` for overrides.

Compose case history and evidence live in its `aegis_case_data` Docker volume,
initialized with the image's non-root owner. This supports the case store's private
file permissions on Windows Docker Desktop. Both services share it, and normal
container recreation or `docker compose down` preserves it. Local Python runs
continue to use the host `compliance_logs/` directory; those existing files are
separate from the Compose volume.

The transaction picker scans the complete development window in batches, then shows
up to 200 actual threshold-breaching alerts, highest score first. It uses the active
model's fixed threshold and does not use fraud labels or the locked evaluation tail
for selection. First load takes longer on the full dataset; scores are cached by
model version and input file fingerprints for five minutes. A dataset with no model
alerts displays an empty-state message.

Training now bootstraps a champion only in an empty artifact store. Later runs produce
challengers and leave serving unchanged:

```bash
# Use a dedicated local governance identity; production still requires Clerk.
AEGIS_DEV_ROLES=model_governance_reviewer python -m scripts.model_ops status
AEGIS_DEV_ROLES=model_governance_reviewer python -m scripts.model_ops compare --candidate v_YYYYMMDD_HHMMSS
AEGIS_DEV_ROLES=model_governance_reviewer python -m scripts.model_ops promote \
  --candidate v_YYYYMMDD_HHMMSS \
  --rationale "Candidate passed the approved development governance gates."
AEGIS_DEV_ROLES=model_governance_reviewer python -m scripts.operational_feedback \
  --output reports/operational_feedback.json
```

PowerShell uses `$env:AEGIS_DEV_ROLES='model_governance_reviewer'` before these
commands. The feedback report contains aggregate RGS dispositions, not fraud labels.

Every path is env-overridable (`DBT_DB_PATH`, `MODELS_ARTIFACTS_DIR`,
`COMPLIANCE_LOGS_DIR`, `AEGIS_CASE_DB_PATH`, `AEGIS_EVIDENCE_DIR`,
`AEGIS_RAW_DATA_DIR`) and defaults to a location relative to the repo root — see
`scripts/config.py`.

### Verification container

The image carries the dbt project, scripts and model artifacts, so `models_artifacts/`
must exist before you build. One version is ~244 MB of joblib, deliberately not in git.
Registered candidates and archived champions are retained for review and rollback;
the image includes every version in the build artifact directory. Use an isolated
artifact store for fixture builds:

```bash
dbt run --profiles-dir .
python scripts/train_models.py
docker build -t aegis-app:latest .
docker run --rm -e AEGIS_SECURITY_MODE=development \
  -v "$PWD/aegis_db.duckdb:/app/aegis_db.duckdb" \
  -v "$PWD/fraudTrain.csv:/app/fraudTrain.csv:ro" \
  -v "$PWD/fraudTest.csv:/app/fraudTest.csv:ro" aegis-app:latest \
  sh -c 'dbt run --profiles-dir . && python -m scripts.verify_pipeline'
```

The DuckDB file and raw CSVs are data and are mounted at runtime. Rebuilding dbt views
inside the container replaces host-specific CSV paths; use a copy of the research
database if you do not want to rebuild that file. CI separately trains fixture models,
verifies the host pipeline, then checks the image's code and model loading without
bind mounts. The image's
command runs `scripts/verify_pipeline.py` and exits; it does **not** serve the
Streamlit dashboard or expose a real-time scoring API.

---

## Analysis tooling

| Command | Purpose |
|---|---|
| `python -m scripts.train_challengers` | Fit and register both calibrated challengers against an existing baseline. |
| `python -m scripts.train_challengers --xgboost-85` | Register one 85% XGBoost candidate with Platt scaling and a workload-constrained threshold. |
| `python -m scripts.benchmark_challengers --candidates XGB_ID RF_ID` | Verify both recorded comparisons, time the models and write the development benchmark. |
| `python scripts/evaluate.py --alert-budget 10` | Evaluate the active detector, its component or raw scores, a logistic baseline, day-block intervals, cost, calibration, subgroups and latency. |
| `python scripts/rolling_validate.py --folds 3 --fast` | Expanding-window retraining and validation of the complete ensemble. `--fast` reduces tree counts but preserves model structure. |
| `python scripts/drift.py --fail-on-significant` | PSI + KS between the training and scoring windows, across all 19 model features. Exits non-zero on significant drift; runs as a gate in CI. Target encodings are compared on their serving-equivalent columns so the gate measures data, not encoding construction ([docs/target-encoding.md](docs/target-encoding.md)). |
| `python scripts/calibration.py` | Brier, ECE/MCE and reliability, reported separately for the alerting region. |
| `python scripts/graph_signal.py` | Bipartite graph density and univariate power of the entity features. |
| `python scripts/case_cli.py --help` | Create, assign, disposition, list, and inspect human-review cases without the dashboard. |
| `python scripts/case_cli.py verify CASE-ID` | Verify the case event chain, projection version, linked files, hashes, sizes, and remote receipt status. Exits 2 on failure. |

### Threshold selection is a business decision

`evaluate.py` assigns each missed fraud its transaction amount and charges a
configurable review cost (default $25) for every alert. These are the original
ensemble operating points with alert counts divided by 164 inclusive calendar
days. The alternative thresholds were explored on the reused development window.

| | Threshold | Alerts/day | Precision | Recall | Total cost |
|---|---|---|---|---|---|
| Saved ensemble (F1 on calibration) | 0.7868 | 8.37 | 85.9% | 62.3% | $217,185 |
| Historical capacity point | 0.5261 | 9.80 | 78.0% | 66.3% | $181,130 |
| Cost-minimising | 0.0206 | 18.07 | 51.9% | 81.3% | **$120,024** |

The lowest modeled cost requires more than twice the current alert volume. Which
operating point is viable depends on staffing and loss assumptions, not AUC alone.

### Calibration

The ensemble's aggregate ECE is small because almost every transaction scores near
the floor. Its flagged development transactions average 0.960 against an observed
fraud rate of 0.859 (+10.1 points). The historical locked tail averaged 0.950
against 0.780 (+17.0 points). Use the ensemble score for ranking.

### Drift monitoring

`drift.py` is the control that would have caught this project's worst bug. The final
Phase 1 mart has zero significant, one moderate, and 18 stable features. The moderate
feature is 90-day `card_txn_cnt` (PSI 0.1705; mean 285.7 → 330.2). A first causal
implementation used lifetime counts and failed badly (PSI 4.98; mean 908.9 → 2,110.2),
which is why the history is bounded. Replaying the original velocity defect still
shows how strong the gate is:

```
txns_24h     PSI=7.608  KS=0.995  mean 4.884 -> 0.014  [SIGNIFICANT]
txns_7d      PSI=5.681  KS=0.966  mean 26.099 -> 0.502 [SIGNIFICANT]
```

Thirty times the significance threshold, on a bug that every null and range check
passed.

### Entity/graph features

A card ↔ merchant bipartite layer is built in
`models/intermediate/int_graph_features.sql` and materialised into the mart, but is
**deliberately not fed to any model**. `card_2hop_fraud_cards` looks strong
univariately (ROC AUC 0.79, better than either risk encoding) yet adding it and its
siblings cut Model 4's PR AUC from 0.797 to 0.180 and lost 419 caught frauds,
because it is a card-level constant derived from training labels. Full measurements
and the mechanism are in [docs/graph-features.md](docs/graph-features.md).

## Testing and CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and PR:

| Job | What it does |
|---|---|
| Lint | `ruff check` on correctness rules only (F, E9, W6). Exists because dead code accumulated twice, including a function renamed at its definition but not its call site — which no test could catch, since nothing imports it. |
| Unit tests | Behavioral coverage of model governance, comparison evidence, inference validation, API authorization, case/evidence integrity, privacy, temporal splits, calibration, capacity, drift, and demonstration isolation. Also runs the synthetic end-to-end demo and dashboard interaction smoke test. |
| dbt pipeline | Generates a small fixture dataset (`tests/fixtures/make_fixture.py`), runs the **real** dbt models and data tests against it — no 500 MB download — then runs the drift gate. |
| Terraform | `fmt -check`, `init -backend=false`, `validate`. No AWS credentials, never touches remote state. |
| Docker | Trains artifacts from the fixture, builds the image, and asserts it is self-contained — dbt project present, artifacts loadable, **with no bind mounts**. Regression guard: `.dockerignore` once excluded `models/`, `models_artifacts/` and the DuckDB file, and `docker-compose` bind-mounted the repo over `/app`, hiding it. |

Several unit tests are explicit regressions for bugs this project shipped: PSI
returning infinity on binary features, the grounding checker rejecting a masked PAN
suffix or an ISO date, graph features leaking back into the model feature lists, and
the workflow file itself being invalid YAML — which fails a run in zero seconds
without executing a single job.

## Data quality controls

`dbt test` runs 17 checks. Five are worth calling out because they encode bugs
this project actually shipped:

| Test | Guards against |
|---|---|
| `assert_target_encodings_are_temporal` | Recomputes every training encoding from strictly earlier labels; catches random-fold or current/future-label leakage. |
| `assert_card_history_is_prior_only` | Recomputes the bounded 90-day prior count and verifies first-event velocity is zero. |
| `assert_evaluation_window_is_chronologically_locked` | Ensures the locked evaluation tail starts after the development window and training rows cannot enter either role. |
| `assert_velocity_no_train_serve_skew` | Velocity features being computed differently at training and scoring time. An earlier version filtered the window on `dataset_split`, which zeroed `txns_24h`/`txns_7d` for 99.5% of test rows while training saw real counts. Null checks passed throughout — zero is not null. |
| `assert_no_degenerate_feature_scale` | Unstable early-history z-scores and divide-by-near-zero values reaching narrative prompts as facts. |

`scripts/verify_pipeline.py` runs the same skew check plus an end-to-end pass:
dbt tests → schema/row checks → inference bounds → case/evidence integrity on the
highest-scoring **alert** in the development window. If the sample contains no transaction
above the threshold it fails rather than drafting from an ordinary one. This gate
does not determine whether RGS has been reached. Add `--with-narrative` to explicitly
invoke paid Bedrock drafting; the default verifier makes no cloud requests.

---

## Scope & limitations

Read this before drawing conclusions from the metrics above.

- **The data is synthetic.** It comes from the Sparkov generator, not real card
  traffic. Simulated fraud has deterministic artefacts that models learn and that do
  not exist in production. The absolute numbers do not transfer.
- **Card fraud is not automatically an AML suspicion.** The model predicts a synthetic
  card-fraud label. That output alone does not establish reasonable grounds to suspect
  money laundering, terrorist financing, or sanctions evasion. Narratives are
  investigation aids, not completed reports or filings.
- **Grounding checks are necessary, not sufficient.** Quantities are verified against
  the payload and a list of unsupported claim types is screened, but no claim-level
  entailment checking is done: a narrative can use only real figures and still draw
  an unsupported inference. Phase 2 requires an active human-review case before a
  narrative can be drafted; Phase 3 preserves both passing drafts and grounding
  failures in the case evidence history.
- **Phase 4A is an auth boundary, not a production login.** A vendor-neutral principal,
  deny-by-default permissions, and organization scoping now protect the case layer.
  The local identity provider is explicitly development-only; production mode fails
  closed until Clerk supplies verified sessions. The SQLite history commits token-free
  identity metadata and is hash-chained, but it is not a signature or external trust
  anchor and is not backed up or retention-managed.
- **Phase 5 is a service boundary, not a public deployment.** The API provides strict,
  versioned workflow contracts and safe health/error behavior, but it has no rate
  limiting, edge gateway, production database, Clerk adapter, load testing, alerting,
  backup/restore process, or service-level objective. It must not be exposed publicly.
- **A verified upload receipt is not a compliance opinion.** A matching S3 checksum
  and VersionId establish the remote object observed by this process. The project does
  not continuously reconcile or restore-test the bucket, and its Terraform retention
  value is illustrative rather than institution-approved.
- **The public test file was historically reused.** Phase 1 prospectively locked its
  final 25%, but earlier versions reported aggregate results over the full file. The
  locked-tail result is disclosed with that caveat; a new external time-forward
  dataset is required for a genuinely blind generalization claim.
- **The meta-score is overconfident in the alerting region** by 10 points on
  development and 17 points on the locked tail. It is
  usable as a ranking; it should not be read as a probability until calibrated.
- **Champion/challenger governance remains local.** Phase 6 prevents silent replacement,
  compares candidates with paired development-window gates, records human promotion,
  and supports rollback. The registry is a local hash chain, not a managed registry or
  independent trust anchor; there is no shadow traffic, canary, production monitor, or
  automatic rollback. Development non-inferiority is not external validation.
- **Analyst feedback is operational, not ground truth.** Aggregate RGS dispositions and
  review time can be compared by model version with small-cohort suppression. They are
  explicitly blocked from training-label use because RGS is not fraud, reviewed alerts
  are selected by the model, and disposition context is incomplete in the feature mart.
- **Nothing is actually deployed.** CI builds and verifies the image on every push,
  `bash deploy.sh --check` performs a local preflight, and the ECS service is defined
  with `desired_count = 0` — the local API exists, but the infrastructure is not
  serving traffic.

---

## Infrastructure reference (Terraform)

Defined in `terraform/` and applied manually. This is an infrastructure exercise,
not evidence of a running service: the ECS service has zero desired tasks, the
container exits after verification, and no load balancer or scoring endpoint exists.

- **Versioned S3 evidence bucket reference** with Object Lock in COMPLIANCE mode,
  server-side encryption, full public-access block, an illustrative five-year policy,
  and lifecycle transition to Glacier at 90 days. Configuration alone is not evidence
  of legal suitability or an operating archive.
- **IAM** task role scoped to `bedrock:InvokeModel` and the compliance bucket; no
  static keys in the task definition. The code invokes a cross-region inference
  profile, so the policy grants the profile ARN *and* the underlying foundation model
  in each region the profile can route to — granting only a single-region
  foundation-model ARN produces `AccessDeniedException` at invoke time.
- **VPC** with a public subnet, IGW and an egress-only security group.
- **ECR** with scan-on-push and untagged-image expiry.
- **ECS Fargate** cluster, task definition and service (`desired_count = 0`).
- Partial S3 backend configuration with DynamoDB locking. Supply your own settings
  using `terraform/backend.hcl.example`; no account-specific state target is committed.

`bash deploy.sh --apply-reference` explicitly provisions this dormant reference using
your backend configuration. It can create paid resources and retention-locked objects;
it does not make the application production-ready. Region/project variables are shared
with Terraform and the ECS image tag records both the model version and Git revision.

---

## Repository layout

```
models/              dbt project (staging → intermediate → marts)
macros/              prequential target-encoding macro
docs/
  str-narrative-design.md  why the hedging blacklist was replaced by grounding checks
  human-review-workflow.md Phase 2 states, invariants, interfaces, and honest boundary
  evidence-integrity.md    Phase 3 preservation, receipts, verification, and limits
  security-privacy.md      Phase 4A identity, authorization, privacy, and Clerk seam
  service-architecture.md  Phase 5 HTTP contracts, readiness, errors, and limits
  model-governance.md      Phase 6 candidate comparison, promotion, rollback, feedback
  graph-features.md        entity/graph layer: built, measured, and rejected
  target-encoding.md       causal encodings, bounded card history, and drift references
  materialization.md       why incremental materialization was measured and rejected
scripts/
  config.py            path + feature-contract resolution shared by every entry point
  pii.py               PAN / name masking
  grounding.py         factual grounding checks for generated narratives
  train_models.py      chronological 3-way split, training, versioned artifacts
  modeling.py          shared ensemble fit/score primitives
  rolling_validate.py  expanding-window ensemble validation
  evaluation_utils.py  uncertainty, calibration, subgroup and split helpers
  inference_engine.py  validation, scoring, alert selection
  case_management.py   persisted human-review/RGS state machine and event history
  case_cli.py          command-line case workflow
  evidence.py          atomic content-addressed files and verified S3 receipts
  sar_agent.py         Bedrock narrative drafting, guardrails, quarantine, optional S3 attempt
  evaluate.py          model comparison, uncertainty, cost, calibration, slices, latency
  calibration.py       Brier / ECE / reliability, incl. the alerting region
  drift.py             PSI + KS between training and scoring windows
  graph_signal.py      bipartite graph density and univariate feature power
  verify_pipeline.py   end-to-end verification
  model_registry.py    artifact manifests + hash-chained champion/challenger registry
  model_comparison.py  paired development-window promotion gates
  model_ops.py         governed compare/promote/rollback/status CLI
  operational_feedback.py aggregate disposition monitoring (never training labels)
  audit_phase1.py      standalone data/artifact audit
  narrative_rendering.py safe, limited HTML rendering for untrusted narrative drafts
  demo.py               isolated synthetic reviewer demo with no cloud credentials
tests/
  *.sql                dbt singular tests (causality, evaluation lock, skew, scale)
  unit/                pytest suite
  fixtures/            generates a small dataset so CI runs the real dbt pipeline
terraform/           AWS infrastructure
.github/workflows/   CI: lint, unit tests, dbt + drift gate, terraform, docker
app.py               Streamlit investigator dashboard
service.py           FastAPI case-service boundary (local; production fails closed)
```

## Roadmap status

Phase 0 (`0.1.0`) established honest terminology and scope. Phase 1 (`0.2.0`) added
causal feature construction, bounded card history, an evaluation lock, rolling
validation, confidence intervals, baseline comparison, operating-capacity analysis,
calibration/slice reporting, and latency measurement. Phase 2 (`0.3.0`) adds the
persisted human-review and RGS state machine, role and rationale guards, concurrency
control, case history, dashboard workflow, and CLI. Phase 3 (`0.4.2`) adds atomic
case-linked evidence, event hash chaining, local integrity verification, and explicit
S3 checksum/version receipts. Phase 4A (`0.5.0`) adds a provider-neutral identity
contract, deny-by-default RBAC, organization isolation, production fail-closed mode,
secret-safe errors, prompt minimization, local file permissions, and TLS-enforced S3
access. Clerk sign-in/session verification is intentionally deferred until after the
service boundary is stable. Phase 5 (`0.6.0`) adds that FastAPI boundary, strict
request/error contracts, request-scoped principal injection, and separate liveness /
fail-closed readiness. It is locally runnable, not publicly deployed. See
[docs/security-privacy.md](docs/security-privacy.md) and
[docs/service-architecture.md](docs/service-architecture.md). Phase 6 (`0.7.0`) adds
candidate registration, paired champion comparison, authorized promotion, rollback,
and aggregate analyst-disposition monitoring. Once the remaining application boundary
is ready, the next priorities are Clerk integration and production deployment,
observability, persistence, and recovery hardening.

Release `0.8.0` audits and repairs these foundations and adds an isolated reviewer demo.
See [the audit report](docs/audit-2026-09.md) for demonstrated fixes and remaining limits.
