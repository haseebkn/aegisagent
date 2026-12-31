# AegisAgent project guide

## The project in one minute

AegisAgent follows a card transaction from model scoring through human review.
It grew out of a Master of Data Science capstone at Memorial University of
Newfoundland. The prototype uses synthetic data to explore how model thresholds
affect investigator workload and how reviewers can verify the history of a case.

## Engineering evidence

| Question | Demonstration | Evidence |
|---|---|---|
| Can features avoid future-information shortcuts? | Prior-only velocity/history; frozen encoding maps at internal holdout boundaries | `models/`, `scripts/modeling.py`, dbt tests |
| Is performance reported honestly under imbalance? | PR AUC, best-base comparison, temporal degradation, uncertainty, alert-region calibration | `MODEL_CARD.md`, historical `reports/` |
| Can an investigator explain an alert's history? | Review states, actors, rationales, optimistic concurrency | Case/service tests |
| Can modified evidence or model state be detected? | File manifests, event replay, projection checks, governed comparisons and rollback | Registry/evidence tests |
| Do people and services have different authority? | Tenant scope, write-only alert ingestion, separate RGS and governance permissions | Security tests |
| Can another engineer reproduce the workflow? | Isolated fixture demo, pinned direct dependencies, Docker, dbt, CI | `python -m scripts.demo` |

## Reviewer walkthrough

Use Python 3.11 and a virtual environment. From the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.demo --serve
```

Allow a few minutes for the first build. The command uses the real feature SQL and
training code with 12,000 synthetic training rows and 2,500 synthetic test rows. It
writes everything under a new `.demo/run-*` directory. A `demo-summary.json` records
generated paths and completed checks. No AWS or Clerk account is needed. The fixture
has an intentionally easy signal and must not be used to advertise model accuracy.
Omit `--serve` to verify without starting a server.

The dashboard uses `http://127.0.0.1:8502` by default (`--port` overrides it).
With the original database/models available, `docker compose up --build -d` also
starts the case API at `http://127.0.0.1:8002/docs`. The picker displays actual model
alerts from the complete development window, ranked by score, without revealing
ground-truth labels. A first full-data load may take longer than the fixture demo.

1. Check the synthetic-data and development-identity notices.
2. Select an alert and compare its component scores with the ensemble score and cutoff.
3. Choose **Create Investigation Case**. Enter an assignment rationale and select
   **Assign to Me & Start Review**.
4. Open the event history and check the actor and time of each transition.
5. Select **Verify Case & Evidence Integrity** to check the event chain and any
   linked evidence. The automated demo also tests evidence preservation separately.

The [case workflow](human-review-workflow.md) describes who can make a
reasonable-grounds-to-suspect decision. The [model governance guide](model-governance.md)
covers the separate permissions for promoting or rolling back a model.

Bedrock narration is optional and requires separately configured credentials. Its
output is unapproved text, not an STR or a substitute for evidence.

## Research provenance and remaining work

The thesis is *Feature-Enhanced Machine Learning Models for Credit Card Fraud
Detection*, Muhammad Haseeb Khan, Master of Data Science, Memorial University of
Newfoundland. It evaluates the individual capstone models. The stacked pipeline,
governance, case service, privacy controls, and evidence workflow are later repository
work. The thesis and current code use different protocols.

Clerk verification remains deliberately deferred. Operational use still needs real
label-delay modeling, external later-period validation, approved calibration/capacity
criteria, managed persistence, backups and restore drills, request limits, monitoring,
and independent security/privacy review. Use synthetic data and localhost for the demo.
