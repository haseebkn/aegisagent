import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime

import boto3

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.case_management import CaseManagementError, CaseStore, ReviewerRole
from scripts.config import COMPLIANCE_LOGS_DIR, EVIDENCE_DIR
from scripts.evidence import EvidenceStore
from scripts.grounding import GroundingReport, check_narrative, correction_prompt
from scripts.inference_engine import NoAlertsInSample, component_scores
from scripts.privacy import minimize_for_narrative, redact_sensitive_text, safe_error_message
from scripts.security import SecurityPrincipal
from scripts.security import AuthenticationRequired, local_development_principal

BEDROCK_MODEL_ID = os.environ.get(
    "BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
BEDROCK_REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")


def _model_signals(p_m2, p_m3, p_m4, score):
    if p_m2 is None and p_m3 is None and p_m4 is None:
        return f"Calibrated single-model score: {score:.4f}"
    return (
        f"Model 2 (Geographic) score: {p_m2:.4f}\n"
        f"Model 3 (Category) score: {p_m3:.4f}\n"
        f"Model 4 (Velocity) score: {p_m4:.4f}\n"
        f"Stacked ranking score: {score:.4f}"
    )


@dataclass(frozen=True)
class GeneratedDraft:
    text: str
    report: GroundingReport


class DraftQuarantined(ValueError):
    """The draft failed review and its quarantine evidence was attached."""


def _authorize_alert(
    txn, meta_score, *, case_store, case_id, model_version, expected_case_version,
    principal, actor=None, actor_role=None,
):
    """Bind external requests and evidence writes to the same active alert."""
    case, identity = case_store.authorize_evidence_attachment(
        case_id, principal=principal, actor=actor, actor_role=actor_role,
        expected_version=expected_case_version,
    )
    if case.trans_num != str(txn.get("trans_num", "")):
        raise ValueError("Narrative transaction must match the case alert")
    if model_version != case.model_version or not math.isclose(
        meta_score, case.model_score, rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("Narrative model version and score must match the case alert")
    return case, identity


def _review_draft(text, facts, p_m2, p_m3, p_m4, meta_score):
    # str(None) would turn a missing provider response into a non-empty draft.
    text = redact_sensitive_text(
        text if isinstance(text, str) else "", transaction_id=facts.get("trans_num"),
    )
    report = check_narrative(
        text, facts, p_m2, p_m3, p_m4, meta_score, require_sections=True,
    )
    return GeneratedDraft(text, report)


def generate_sar_narrative(
    txn, p_m2, p_m3, p_m4, meta_score, client=None, *,
    case_id, model_version, expected_case_version, case_store, principal=None,
) -> GeneratedDraft | None:
    """Return a reviewed 5W+H draft or quarantine candidate, or None on transport failure."""
    source = dict(txn)
    txn = minimize_for_narrative(source)

    def number(field, places, prefix=""):
        value = txn.get(field)
        return "N/A" if value is None else f"{prefix}{value:.{places}f}"

    system_instruction = (
        "You are assisting a Canadian financial-crime investigator by drafting a 5W+H "
        "investigation narrative from the supplied transaction and model signals. This "
        "is a decision-support draft, not a completed or submitted FINTRAC STR.\n"
        "Your narrative must follow the 5W+H framework (Who, What, When, Where, Why, How).\n"
        "The WHY section must identify which observations merit human assessment under "
        "the Canadian reasonable-grounds-to-suspect (RGS) framework. Do not state that "
        "RGS has been reached and do not recommend or claim that a filing is required.\n"
        "GROUNDING RULES -- these govern everything else:\n"
        "1. Every figure you state must appear in the transaction payload below, or be "
        "arithmetic derived from figures in it. Never invent a number.\n"
        "2. Never assert anything about data you were not given. You have no prior "
        "transaction, no previous location, no travel time, no device or IP telemetry, "
        "no linked accounts, no KYC record and no case history. Do not reference them.\n"
        "3. Do not compare measurements taken over different time windows as though they "
        "were the same quantity (a 7-day count is not a rate relative to a 24-hour count).\n"
        "4. Separate observation from inference. State the observed facts, then state what "
        "they may support further assessment of. The reporting entity's authorized human "
        "reviewer—not this model—determines whether RGS is reached. Do not assert proven "
        "conclusions, and remember that overstating certainty is a defect, not a "
        "virtue. Write plainly and avoid vague hedging, but never claim more than the data "
        "supports.\n"
        "5. Use the merchant name only for identification. Do not infer risk from its "
        "spelling or formatting.\n"
        "6. Describe scores as model signals. Never interpret a score as the chance "
        "that this particular customer committed fraud.\n"
        "Output exactly the sections WHO, WHAT, WHEN, WHERE, WHY, HOW, in this order, "
        "each heading on its own line with text beneath it. No preamble or postscript."
    )
    
    prompt = f"""Transaction Data:
- Transaction Number: {txn.get('trans_num', 'N/A')}
- Date/Time: {str(txn.get('trans_date_trans_time', 'N/A'))}
- Credit Card (masked): {txn['cc_num']}
- Customer reference: cardholder associated with {txn['cc_num']}
- Merchant: {txn.get('merchant', 'N/A')} (Category: {txn.get('category', 'N/A')})
- Amount: {number('amt', 2, '$')}

Engineered Signals:
- Distance from home: {number('distance_km', 2)} km
- Night Transaction: {'Yes' if txn.get('night', 0) == 1 else 'No'}
- Card Mean Transaction: {number('card_mean_amt', 2, '$')}
- Transaction Amount Z-score: {number('amt_z_card', 2)}
- Card 24h Transaction Velocity: {txn.get('txns_24h', 0)}
- Card 7d Transaction Velocity: {txn.get('txns_7d', 0)}
- Transaction Category Risk: {number('category_risk', 6)}

Model signals:
{_model_signals(p_m2, p_m3, p_m4, meta_score)}

Generate the 5W+H investigation narrative draft now. Use only the figures above. The WHY section may identify observations relevant to an investigator's RGS assessment, but it must not claim that RGS has been reached or that an STR must be filed."""
    
    def message(role, text):
        safe = redact_sensitive_text(text, transaction_id=txn["trans_num"])
        return {"role": role, "content": [{"type": "text", "text": safe}]}

    messages = [message("user", prompt)]
    max_retries = 3
    draft = None
    for attempt in range(max_retries + 1):
        # A case can change during a request. Recheck before every retry.
        _authorize_alert(
            source, meta_score, case_store=case_store, case_id=case_id,
            model_version=model_version, expected_case_version=expected_case_version,
            principal=principal,
        )
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 4096,
            "system": system_instruction,
            "messages": messages,
            "temperature": 0.1
        })
        
        print(f"Sending request to AWS Bedrock {BEDROCK_REGION} (Attempt {attempt + 1}/{max_retries + 1})...")
        try:
            if client is None:
                client = boto3.client('bedrock-runtime', region_name=BEDROCK_REGION)
            response = client.invoke_model(
                modelId=BEDROCK_MODEL_ID,
                body=body
            )
            response_body = json.loads(response["body"].read())
        except Exception as e:
            print(
                f"ERROR calling AWS Bedrock API on attempt {attempt + 1}: "
                f"{safe_error_message(e)}"
            )
            continue

        # Keep validation outside the provider exception handler. An internal
        # validation error must not trigger another paid external request.
        blocks = response_body.get("content") if isinstance(response_body, dict) else None
        first = blocks[0] if isinstance(blocks, list) and blocks else None
        text = first.get("text") if isinstance(first, dict) else None
        draft = _review_draft(text, txn, p_m2, p_m3, p_m4, meta_score)
        if draft.report.ok:
            print(f"SUCCESS: grounding passed on attempt {attempt + 1}. {draft.report.summary()}")
            return draft

        print(f"WARNING: attempt {attempt + 1} failed grounding. {draft.report.summary()}")
        if attempt < max_retries:
            messages.append(message("assistant", draft.text.strip() or "[Empty response]"))
            messages.append(message("user", correction_prompt(draft.report)))
    # A transport failure on the last attempt must not discard an earlier rejection.
    return draft


def save_sar_report(
    txn,
    p_m2,
    p_m3,
    p_m4,
    meta_score,
    narrative,
    output_dir=None,
    *,
    case_id,
    model_version,
    actor=None,
    actor_role=None,
    principal: SecurityPrincipal | None = None,
    expected_case_version,
    case_store=None,
    evidence_store=None,
    s3_client=None,
    archive_bucket=None,
):
    """Preserve and link a grounded draft (or quarantine evidence) to an active case."""
    case_store = case_store or CaseStore()
    case, identity = _authorize_alert(
        txn, meta_score, case_store=case_store, case_id=case_id, model_version=model_version,
        expected_case_version=expected_case_version, principal=principal, actor=actor,
        actor_role=actor_role,
    )
    if evidence_store is None:
        evidence_root = EVIDENCE_DIR if output_dir is None else os.path.join(output_dir, "evidence")
        evidence_store = EvidenceStore(evidence_root)
    facts = minimize_for_narrative(txn)
    draft = _review_draft(narrative, facts, p_m2, p_m3, p_m4, meta_score)
    narrative, report = draft.text, draft.report
    trans_num = facts["trans_num"]
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")

    if not report.ok:
        evidence_type = "narrative_quarantine"
        report_content = (
            "REJECTED BY GROUNDING REVIEW\n"
            f"Preserved for human review: {generated_at}\n"
            f"{report.summary()}\n"
            f"Transaction: {trans_num}\n"
            f"Alert score: {meta_score:.4f}\n"
            f"{'=' * 70}\n{narrative}\n"
        )
    else:
        evidence_type = "narrative_draft"
        report_content = f"""======================================================================
INVESTIGATION NARRATIVE DRAFT -- NOT A FINTRAC FILING
Generated for human review: {generated_at}
Status: DRAFT / NOT APPROVED / NOT SUBMITTED
======================================================================
METADATA:
Transaction Number:     {trans_num}
Case Model Version:     {case.model_version}
Case Alert Threshold:   {case.threshold:.4f}
Credit Card (masked):   {facts['cc_num']}
Transaction Amount:     ${txn.get('amt', 0.0):.2f}
Merchant Name:          {facts['merchant'] if facts['merchant'] is not None else 'N/A'}
Merchant Category:      {facts['category'] or 'N/A'}
Distance from Home:     {txn.get('distance_km', 0.0):.2f} km

GROUNDING REVIEW:       {report.summary()}

MODEL SIGNALS:
{_model_signals(p_m2, p_m3, p_m4, meta_score)}
======================================================================
NARRATIVE:
{narrative}
======================================================================
"""
    s3_bucket = os.environ.get("COMPLIANCE_S3_BUCKET") if archive_bucket is None else archive_bucket
    receipt = evidence_store.preserve_text(
        case_id=case_id,
        evidence_type=evidence_type,
        content=report_content,
        archive_bucket=s3_bucket,
        s3_client=s3_client,
    )
    case_store.attach_evidence(
        case_id,
        receipt=receipt,
        actor=actor,
        actor_role=actor_role,
        principal=identity,
        expected_version=expected_case_version,
    )
    archive = receipt.archive_receipt
    if archive and archive.get("verified"):
        print(
            f"VERIFIED ARCHIVE: s3://{archive['bucket']}/{archive['key']} "
            f"version={archive['version_id']} checksum={receipt.sha256}"
        )
    elif archive:
        print(
            "UNVERIFIED ARCHIVE ATTEMPT: "
            f"{archive['error_type']}: {safe_error_message(archive['error'])}"
        )
    print(
        f"Evidence {receipt.evidence_id} linked to {case_id}: {receipt.local_path} "
        f"sha256={receipt.sha256}"
    )
    if not report.ok:
        raise DraftQuarantined(
            f"Grounding review failed: {report.summary()} Narrative preserved as "
            f"evidence {receipt.evidence_id} at {receipt.local_path}."
        )
    return receipt.local_path

def _highest_risk_alert(sample_size):
    """Score a slice of the development holdout and return its riskiest alert.

    The agent is always driven by genuine model output, and only ever reports on a
    transaction the model actually flagged -- there is no mode in which a narrative
    is written from invented scores, or from a transaction below the threshold.
    """
    from scripts.config import ARTIFACTS_DIR, resolve_model_dir
    from scripts.inference_engine import (development_sample, load_models, run_inference,
                                          select_highest_risk_alert)

    df = development_sample(sample_size)

    model_dir = resolve_model_dir(ARTIFACTS_DIR)
    meta_probs, p_m2, p_m3, p_m4, triggered = run_inference(df, *load_models(model_dir))
    i = select_highest_risk_alert(meta_probs, triggered)
    return (df.iloc[i].to_dict(), *component_scores(i, p_m2, p_m3, p_m4),
            float(meta_probs[i]), int(triggered.sum()), len(df), model_dir.name)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a 5W+H investigation narrative draft for the riskiest alert.")
    parser.add_argument('--sample-size', type=int, default=10000,
                        help='Test-split rows to score before picking the riskiest alert. '
                             'At 0.39%% prevalence a few hundred rows usually contain no '
                             'alert at all.')
    parser.add_argument('--output-dir', type=str, default=str(COMPLIANCE_LOGS_DIR))
    parser.add_argument('--case-id', required=True,
                        help='Existing under-review case for the selected alert.')
    parser.add_argument('--actor', required=True, help='Identified reviewer preserving evidence.')
    parser.add_argument('--role', choices=[role.value for role in ReviewerRole], required=True)
    parser.add_argument('--expected-case-version', type=int, required=True)
    args = parser.parse_args()

    try:
        principal = local_development_principal(
            subject=args.actor,
            roles=[args.role],
        )
    except AuthenticationRequired as exc:
        raise SystemExit(f"AUTHENTICATION_REQUIRED: {exc}") from exc

    print("=== INVESTIGATION NARRATIVE DRAFTING ASSISTANT ===")
    print(f"Scoring {args.sample_size} development-holdout transactions with demo artifacts...")
    try:
        txn, p_m2, p_m3, p_m4, meta_score, n_alerts, n_scored, model_version = _highest_risk_alert(
            args.sample_size)
    except NoAlertsInSample as e:
        print(f"No narrative draft generated: {e}")
        raise SystemExit(1)
    print(f"{n_alerts} alert(s) in {n_scored:,} scored transactions.")
    print(f"Riskiest alert score={meta_score:.4f}  "
          f"ground-truth is_fraud={int(txn.get('is_fraud', -1))}")

    context = dict(
        case_id=args.case_id, model_version=model_version,
        principal=principal, expected_case_version=args.expected_case_version,
        case_store=CaseStore(principal=principal),
    )
    try:
        draft = generate_sar_narrative(txn, p_m2, p_m3, p_m4, meta_score, **context)
        if draft is None:
            raise SystemExit("Failed to generate a draft. Verify AWS credentials and Bedrock access.")
        # Recheck both case and content, including failed responses destined for quarantine.
        save_sar_report(
            txn, p_m2, p_m3, p_m4, meta_score, draft.text, args.output_dir, **context,
        )
    except (CaseManagementError, ValueError) as exc:
        raise SystemExit(f"DRAFT_VALIDATION_ERROR: {safe_error_message(exc)}") from exc


if __name__ == "__main__":
    main()
