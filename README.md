# AegisAgent: Fraud Detection & Investigation Narrative Drafting

[![CI](https://github.com/haseebkn/aegisagent/actions/workflows/ci.yml/badge.svg)](https://github.com/haseebkn/aegisagent/actions/workflows/ci.yml)

AegisAgent flags historical card transactions for investigation. Reviewers can
inspect an alert, open a case, record their rationale and verify the evidence
history. Optional AI drafting helps a reviewer prepare an investigation narrative.

The project grew out of a Master of Data Science capstone at Memorial University
of Newfoundland. It uses **public synthetic data**. A human reviewer decides
whether there are reasonable grounds to suspect money laundering. The application
has no regulatory filing capability. See [regulatory scope](docs/regulatory-scope.md).

## Start here

[Walk through a case](docs/portfolio.md#reviewer-walkthrough) ·
[Explore the model results](MODEL_CARD.md) ·
[Set up the full dataset](docs/technical-reference.md#setup)

From the repository root, use a Python 3.11 virtual environment and run

```bash
python -m pip install -r requirements-dev.txt
python -m scripts.demo --serve
```

The demo generates 14,500 synthetic transactions under a new `.demo/run-*`
directory, builds the dbt features, trains a small model and checks the case
workflow. It then serves the dashboard at [localhost:8502](http://127.0.0.1:8502).
Allow a few minutes for the first run. The demo works without a dataset download
or cloud credentials.

Use `--port PORT` or `AEGIS_DASHBOARD_PORT` to change the port. Omit `--serve`
to run the checks and exit. The demo data tests the software. The research
results below come from a separate evaluation.

## Watch the walkthrough (2:17)

Follow a model alert through case assignment and evidence verification.
The recording uses synthetic transactions and local storage. It covers the
historical model results and the limits of the demo.

https://github.com/user-attachments/assets/bf3461e3-96d8-4d42-baf9-cb2939137cc1

<details>
<summary>Linked thumbnail and text alternatives</summary>

[![Watch the AegisAgent portfolio walkthrough (2 minutes 17 seconds)](docs/media/aegisagent-walkthrough-thumbnail.png)](https://github.com/haseebkn/aegisagent/issues/7)

[Read the transcript](docs/media/aegisagent-walkthrough-transcript.txt) ·
[Download captions](docs/media/aegisagent-walkthrough.srt)

</details>

## How it works

1. **Build features.** dbt and DuckDB reconstruct spending history and transaction
   velocity using information available before each transaction.
2. **Rank alerts.** The dashboard scores the development window and displays up to
   200 alerts at or above the saved cutoff, ordered by score.
3. **Review a case.** Streamlit and the FastAPI case service share rules for
   [case transitions](docs/human-review-workflow.md) and organization access.
4. **Verify evidence.** A hash chain links case events. File hashes let reviewers
   check [preserved evidence](docs/evidence-integrity.md). Optional Bedrock
   [narrative drafts](docs/str-narrative-design.md) require human review.

## How performance changed over time

The saved ensemble's precision and recall fell on the later period. Both windows
come from the same synthetic dataset, and earlier work used the full file.
These historical results predate revisions to the training pipeline.

| Metric | Development | Locked tail |
|---|---:|---:|
| Rows / frauds | 416,789 / 1,891 | 138,930 / 254 |
| **Ensemble PR AUC** | **0.7766** | **0.6711** |
| Day-block 95% CI | 0.7511–0.8020 | 0.5847–0.7630 |
| ROC AUC | 0.9905 | 0.9882 |
| Precision at 0.7868 | 85.9% | 78.0% |
| Recall at 0.7868 | 62.3% | 55.9% |

The strongest individual forest ranked transactions better than the ensemble
in both windows. The ensemble also overestimated fraud frequency among alerts,
so reviewers should treat its score as a ranking signal. See the
[model card](MODEL_CARD.md) for subgroup recall, calibration and validation limits.

## Why the ensemble stayed active

An XGBoost candidate trained on 85% of the training window reached **0.8251
development PR AUC**. Its recall of 59.44% fell below the 60.35% promotion
threshold, leaving the saved ensemble active. See the
[comparison report](reports/xgboost_85_comparison.json) and
[model promotion rules](docs/model-governance.md).

## Scope & limitations

Use synthetic data and local development identities only. Production use would
require external validation, verified authentication, independent evidence
storage and tested recovery. The [Terraform configuration](docs/technical-reference.md#infrastructure-reference-terraform)
describes a reference environment with zero running tasks by default.

## Documentation

- [Project background and reviewer walkthrough](docs/portfolio.md)
- [Technical reference](docs/technical-reference.md) including Docker, the case API,
  full-data training, analysis tools and CI
- [Evaluation reports](reports/) and [audit findings](docs/audit-2026-09.md)
- [Security and privacy](docs/security-privacy.md) and [service architecture](docs/service-architecture.md)
- [Changelog](CHANGELOG.md) and [MIT license](LICENSE)
