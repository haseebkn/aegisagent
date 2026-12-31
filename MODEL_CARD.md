# AegisAgent model card

**Version:** 0.8.0

**Status:** portfolio/research baseline

**Last updated:** 2026-12-30

The saved ensemble remains the serving champion. The historical Phase 1 results
and the two development-only experiments have separate provenance. Release 0.8.0
freezes internal holdout encodings and corrects calendar exposure. Re-scoring
the saved champion does not give it the revised training procedure. The locked
tail was left closed throughout the challenger experiment.

## Model overview

AegisAgent is a stacked binary classifier for the fraud label in the public Sparkov
synthetic credit-card transaction dataset. Three base models—a geographic random
forest, a category-focused XGBoost model, and a velocity random forest—feed a logistic
regression meta-model. The current calibration-selected demo threshold is 0.7868.

## Intended use

- Demonstrate causal tabular feature engineering, temporal validation, evaluation
  under class imbalance, drift/calibration analysis, and investigation support.
- Rank historical synthetic transactions and create demo investigation alerts.
- Support portfolio discussion about model governance and system limitations.

## Out-of-scope and prohibited interpretations

- Real payment authorization, account blocking, adverse action, or autonomous case
  disposition.
- A determination that fraud, money laundering, terrorist financing, or sanctions
  evasion occurred.
- A reasonable-grounds-to-suspect determination or automated FINTRAC reporting.
- Claims of production readiness, regulatory compliance, or performance on real
  Canadian financial-institution data.

## Data and temporal protocol

The model uses the Kaggle-hosted Sparkov synthetic dataset: 1,296,675 training rows
and 555,719 later-period rows. Model fitting divides the training file chronologically
into 70% base-model, 15% meta-model, and 15% threshold-selection windows.

The later file is split chronologically into 416,789 development rows and a final
138,930-row evaluation tail. The tail was prospectively locked in Phase 1, but is not
historically pristine because earlier project versions reported aggregate metrics
over the entire file. A new external time-forward dataset remains necessary.

## Feature availability

- Target encodings and their global smoothing prior now use only training labels
  from strictly earlier timestamps. Transactions at the same time cannot share labels.
- Card count, mean, and standard deviation use the strictly preceding 90 days.
- Transaction velocity uses strictly preceding 24-hour and 7-day windows.
- Amount z-score is neutral until five prior transactions exist.
- Scoring target encodings are frozen from the training period and never consume
  scoring labels.

The historical full-data run passed the 15 dbt checks in place at the time.
Its results below predate the [same-timestamp correction](docs/target-encoding.md).
Rebuilding the mart and retraining are required to measure the corrected recipe.

## Evaluation results

| Metric | Development | Prospectively locked tail |
|---|---:|---:|
| Rows / positives | 416,789 / 1,891 | 138,930 / 254 |
| Ensemble PR AUC | 0.7766 | 0.6711 |
| Day-block bootstrap 95% CI | 0.7511–0.8020 | 0.5847–0.7630 |
| ROC AUC | 0.9905 | 0.9882 |
| Precision at 0.7868 | 85.9% | 78.0% |
| Recall at 0.7868 | 62.3% | 55.9% |
| Alerts/day | 8.5 | 6.1 |
| Alert-region calibration gap | +10.1 points | +17.0 points |

Three expanding-window validations produce PR AUC 0.7655, 0.7215, and 0.8373
(mean 0.7748; worst 0.7215). A simple logistic baseline reaches PR AUC 0.3140 on
development and 0.1636 on the locked tail. Reports are in [reports/](reports/).

### Recall by gender on the development holdout

At the saved ensemble cutoff (0.7868), the model flagged 552 of 1,043 frauds
for the synthetic dataset's `F` label (52.92%) and 627 of 848 for `M` (73.94%).
The [reported subgroup recalls](reports/development_evaluation.json) differ by
**21.01 percentage points** before rounding.

The groups have different mixes of merchant categories. Giving both groups
the same mix yields recall of 59.49% for `F` and 65.68% for `M`, a gap of
**6.19 percentage points**. For each group, we weighted recall in each of
the 14 categories by that category's share of all 1,891 development frauds.
Some groups have as few as five frauds in a category. This descriptive
comparison cannot establish the cause of the gap or predict real-world fairness.

### The ensemble does not win on ranking

Comparing the ensemble only against a weak logistic baseline would overstate what
stacking buys. Against the strongest single base learner it loses on PR AUC:

| | PR AUC (dev) | PR AUC (locked) | ECE (dev) | ECE (locked) |
|---|---:|---:|---:|---:|
| Model 4 (velocity RF) | **0.7835** | **0.6825** | 0.00291 | 0.00320 |
| Stacked ensemble | 0.7766 | 0.6711 | **0.00082** | **0.00125** |

The raw forest led by 0.0069 on development and 0.0114 on the locked tail.
Overlapping marginal intervals cannot establish whether a paired difference
is significant. The ensemble had lower ECE and Brier scores in the original
reports. Model 4 had lower worst-bin error (0.2956 vs 0.3615 on development).
Those observations motivated testing calibration on standalone models.

## Calibrated single-model experiment

The baseline is the exact saved ensemble `v_20260828_002211`, with its original
threshold. The two challengers use the same ordered 18 Model 4 features.
XGBoost uses 350 histogram trees of maximum depth 6. The independent forest
uses the ensemble's Model 4 recipe with standardized inputs, 300 trees, a
minimum of five observations per leaf and balanced subsample weights.

Both classifiers fit the first 907,672 training rows. The next 194,501 rows
are for calibration. Platt scaling fits a sigmoid to clipped log odds.
Isotonic regression fits a nondecreasing mapping and can introduce ties.
The first 129,667 rows in that window fit both methods. The following 64,834
choose the lower Brier score. After refitting the selected map on the full
window, the final 194,502 training rows set the maximum-F1 threshold.
Each scoring window uses target encodings frozen at its start.

All three bundles score 416,789 development transactions with 1,891 frauds.
The evaluation spans 164 inclusive calendar days. This corrects the historical
ensemble workload from 8.48 to 8.37 alerts/day for the same 1,373 alerts.
The development window has been consulted before. Comparisons measure the
saved deployment against new pipelines and cannot isolate the effect of
changing the classifier from that of the revised training procedure.

### Development results

| Metric | Saved ensemble | XGBoost | Standalone Model 4 |
|---|---:|---:|---:|
| Calibration | Original stack | Isotonic | Platt |
| Threshold | 0.7868 | 0.3010 | 0.6165 |
| PR AUC (average precision) | 0.7766 | 0.7703 | 0.7830 |
| ROC AUC | 0.9905 | 0.9926 | 0.9857 |
| Precision | 85.87% | 82.64% | 86.21% |
| Recall | 62.35% | 63.46% | 62.14% |
| Brier score | 0.001980 | 0.001830 | 0.001838 |
| ECE, 10 uniform bins | 0.000815 | 0.000643 | 0.000582 |
| Mean alert score minus observed rate | +10.08 pp | −3.91 pp | +6.77 pp |
| Alerts | 1,373 | 1,452 | 1,363 |
| Alerts/day | 8.37 | 8.85 | 8.31 |
| Frauds flagged | 1,179 | 1,200 | 1,175 |
| Fraud amount flagged | $811,212.27 | $763,317.80 | $810,542.23 |
| Share of labeled fraud amount | 81.60% | 76.79% | 81.54% |
| Registered bundle | 300.96 MiB | 0.92 MiB | 76.98 MiB |
| Median batch time | 2,299.7 ms | 223.4 ms | 1,241.5 ms |
| Batch p95 | 2,775.1 ms | 245.0 ms | 1,637.2 ms |

The batch benchmark used the first 5,000 ordered development rows in a local
Linux CPU container, with one worker, one warm-up and seven timed runs.
It includes feature validation and scoring. Loading the artifacts and reading
the database are excluded. The machine was shared. Absolute latency and the
seven-run p95 are descriptive and should be remeasured on deployment hardware.
Model 4 reduced registered size by 74.4% and median batch time by 46.0%.

On forward calibration-selection rows, XGBoost's Brier scores were 0.002647
raw, 0.002433 with Platt and 0.002406 with isotonic. For Model 4 the same
sequence was 0.002489, 0.002261 and 0.002296. The method for each classifier
was fixed before evaluating development data.

**Calibration did not transfer equally well.** On development data, raw
XGBoost achieved 0.7850 PR AUC, 0.001808 Brier and 0.000512 ECE. All three
metrics worsened after isotonic calibration. Isotonic plateaus tie scores
that previously ranked separately. Platt scaling preserved
Model 4's 0.7830 PR AUC and improved its Brier score from 0.002071 to
0.001838. Raw scores are diagnostics. They have no separately approved
threshold or promotion report. Test an uncalibrated option prospectively
before drawing deployment conclusions.

**Model 4 passed the original policy.** The 95% interval for candidate minus
ensemble PR AUC was [+0.00249, +0.01010] across 500 paired day-block samples.
It passed the recall, Brier and workload limits as well. It generated ten
fewer alerts, flagged four fewer frauds and covered $670.04 less labeled
fraud. Among its alerts the mean calibrated score was 0.930 against an
observed fraud frequency of 0.862. Residual overconfidence warrants review.
The original report predates the tighter Brier limits and requires a new
comparison before promotion.

**XGBoost missed the ranking requirement.** Its paired interval was
[−0.01697, +0.00422]. The lower bound fell below the −0.010 margin.
It had the lowest Brier score in the original experiment and flagged 21 more frauds, but covered
$47,894.47 less labeled fraud. Dollar coverage measures flagged transaction
amounts and does not estimate recoveries.

The serving pointer is unchanged. Pairing measures sampling variability on
these historical days. It cannot account for all prior development choices
or establish performance on future traffic. Any replacement still requires
an explicit reviewer decision. See the [benchmark](reports/challenger_benchmark.json)
and [reproduction instructions](docs/model-governance.md#reproducing-the-single-model-experiment).

## Follow-up with 85% XGBoost

**Registered candidate `v_20261230_194441_572771_xgboost85` failed the recall gate.**
The version is available for review. The original ensemble remains active.

The classifier used the same 18 features, 350 trees and seed 42 as the earlier
XGBoost candidate. It fit 1,102,173 rows. Platt calibration used the next
97,251 rows. The last 97,251 training rows covered 37 calendar days and had
a budget of 370 alerts. The highest-F1 feasible cutoff was 0.7525605458711468,
producing 369 alerts on those rows. The cutoff stayed fixed for evaluation.

| Development metric | Saved ensemble | 85% XGBoost |
|---|---:|---:|
| PR AUC | 0.7766 | 0.8251 |
| Brier score | 0.001980 | 0.001535 |
| Precision | 85.87% | 94.22% |
| Recall | 62.35% | 59.44% |
| Mean alert score minus observed rate | +10.08 pp | +1.25 pp |
| Alerts/day | 8.37 | 7.27 |
| Alerts | 1,373 | 1,193 |
| Frauds flagged | 1,179 | 1,124 |
| Fraud amount flagged | $811,212.27 | $690,115.32 |

The paired 95% interval for the PR AUC difference was [+0.03729, +0.05917]
across 500 day-block samples. The new Brier ceiling was 0.002079, using the
smaller of 5% relative and 0.0001 absolute deterioration. Ranking, Brier and
alert volume passed. The recall floor of approximately 60.35% required
at least 1,142 of 1,891 frauds. The candidate fell 18 cases short. It flagged
125 fewer false positives and $121,096.95 less labeled fraud than the ensemble.

Earlier exploratory work on this reused development window motivated the
85% fit and Platt choice. The cutoff came from training data alone. The
comparison measures the combined recipe change on synthetic data and does
not establish future performance. The locked tail remained closed.
See the [registered comparison](reports/xgboost_85_comparison.json) and
[reproduction steps](docs/model-governance.md#registering-the-85-xgboost-candidate).

## Operating-point limitations

The ensemble threshold maximizes F1 on a dedicated window. Different staffing
or cost assumptions favor different cutoffs. The original development
operating points below use 164 days for the average workload.

| Ensemble cutoff | Alerts/day | Precision | Recall |
|---|---:|---:|---:|
| 0.7868, served | 8.37 | 85.9% | 62.3% |
| 0.5261, historical capacity point | 9.80 | 78.0% | 66.3% |
| 0.0206, modeled cost minimum | 18.07 | 51.9% | 81.3% |

The cost model is illustrative and assumes a $25 review cost and fraud amount as the
false-negative loss. It is not institution-specific economics.

## Known methodological limitations

- Synthetic generator artifacts limit external validity and likely make the task
  easier than real-world fraud detection.
- The locked tail is prospective only from Phase 1, not historically untouched.
- The score is materially overconfident where investigators see it and must be
  treated as a ranking, not a probability.
- Supported subgroup slices show varying recall, including zero-recall categories
  with few positives. They are diagnostic, not a fairness certification.
- Drift has zero significant, one moderate, and 18 stable features. The moderate
  feature is 90-day card transaction count (PSI 0.1705).
- No external validation or causal estimate of intervention benefit exists. Phase 6
  adds local champion/challenger governance and aggregate disposition monitoring, but
  neither is evidence of production effectiveness.

## Regulatory and human-oversight limitations

The target is card fraud, not money laundering or terrorist financing. A threshold
breach creates a model alert only. An authorized reporting-entity reviewer must
evaluate facts, context, and relevant indicators and decide whether RGS is reached.
See [docs/regulatory-scope.md](docs/regulatory-scope.md).

The Phase 2 demo persists threshold-breaching alerts as cases and enforces the path
`alert_open → under_review → rgs_not_reached / rgs_reached`. Starting review requires
an identified investigator and rationale; only the `authorized_rgs_reviewer` role can
record a terminal disposition. Every transition records an actor, role, rationale,
timestamp, and case version. An RGS-reached disposition does not create or submit a
report—it hands off to an approved reporting workflow outside this project.

Phase 5 places this same domain workflow behind a versioned local HTTP API. The API
does not add a model claim or regulatory capability: it provides transport contracts,
request-scoped identity injection, concurrency responses, and health semantics only.
HTTP alert creation requires the dedicated `alert_ingestor` service role; investigator
and RGS-review identities cannot submit caller-selected scores as verified model output.

Phase 6 compares a candidate and champion on the same development holdout with a
paired calendar-day bootstrap and operating-policy gates. Passing those gates does not
promote automatically: a model-governance reviewer must provide a rationale, and the
registry verifies artifact manifests, comparison metrics and policy gates, and report
hashes before changing the serving pointer. These checks live in the registry domain,
not only in its command-line wrapper.
This is a local governance demonstration, not independent validation.

The optional LLM output is an unapproved narrative draft available during active
human review. Numeric grounding reduces
some hallucinations but does not prove entailment or completeness. The project does
not implement a complete FINTRAC form, reporting approval, submission, receipt
tracking, or amendment workflow.

Drafts and grounding-failure quarantines are preserved atomically as content-addressed
case evidence. The case ledger records their SHA-256, byte size, location, and any S3
version/checksum receipt. Hash-chain and file verification detects accidental edits,
missing artifacts, broken links, and unverified archive attempts; it is not a digital
signature or protection against a privileged actor rewriting both the database and
the evidence.

## Privacy, security, and deployment limitations

The Bedrock request uses a strict allowlist: PANs are masked, and names, demographics,
occupation, address/postal data, and exact customer/merchant coordinates are excluded.
This remains sensitive transaction data and is not anonymous. Phase 4A adds a
provider-neutral identity contract, deny-by-default permissions, organization-scoped
case access, and token-free identity audit metadata. The development identity provider
is self-attested and cannot run in production mode; production remains unavailable
until Clerk session verification is integrated. The SQLite history is append-only
through the application API and hash-verifiable, but is
not independently anchored or a compliant record archive. Local storage is not
replicated or backed up. S3 archival is optional and is considered verified only when
a checksum and VersionId are returned; the Terraform retention value is illustrative,
not a compliance opinion. HTML rendering, encryption-key governance, recovery,
retention approval, full production authentication, and access monitoring require hardening. It must use synthetic data
only in its current state.

Aggregate terminal RGS dispositions can be reported by model version for operational
monitoring. They are explicitly marked ineligible as model-training labels: RGS is not
the synthetic fraud target, reviewed alerts are selection-biased, and dispositions
depend on contextual evidence unavailable to the model.

Nothing serves production traffic. Streamlit and the Phase 5 case API run locally.
The image retains the verifier as its default command, while Docker Compose can start
the API for development. Terraform defines an AWS reference scaffold with an ECS
desired count of zero; there is no public endpoint, scoring API, load balancer,
operational SLA, or verified incident-response process.

## Next validation gate

Acquire or generate a genuinely external later-period dataset, freeze the entire
pipeline before access, recalibrate on a separate window, define subgroup acceptance
criteria with domain owners, and document the institution-specific alert-capacity
and loss model before making any operational claim.
