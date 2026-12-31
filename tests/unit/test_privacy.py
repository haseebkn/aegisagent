import io
import json
from pathlib import Path

import pytest

from scripts import sar_agent
from scripts.case_management import (
    AuthorizationError, CaseNotFound, CaseStore, ConcurrencyError, InvalidTransition,
)
from scripts.evidence import EvidenceStore
from scripts.privacy import (
    NARRATIVE_ALLOWLIST,
    PROHIBITED_EXTERNAL_FIELDS,
    minimize_for_narrative,
    redact_sensitive_text,
)
from scripts.security import (
    ALERT_INGESTOR, INVESTIGATOR, MODEL_GOVERNANCE_REVIEWER, local_development_principal,
)


def draft_text(observation):
    return (f"## WHO\nMasked cardholder\n## WHAT\n{observation}\n## WHEN\nRecorded time\n"
            "## WHERE\nAt the merchant\n## WHY\nHuman RGS assessment needed under FINTRAC guidance.\n"
            "## HOW\nModel alert")


@pytest.fixture
def case_context(tmp_path):
    def prepare(txn, score):
        identity = local_development_principal(
            subject="test-reviewer", roles=[INVESTIGATOR, ALERT_INGESTOR],
        )
        store = CaseStore(tmp_path / "cases.sqlite3", principal=identity)
        case = store.create_alert_case(
            trans_num=txn["trans_num"], model_score=score,
            threshold=0.5, model_version="test-model",
        )
        case = store.start_review(
            case.case_id, expected_version=case.version,
            rationale="Accepted alert for synthetic narrative testing.",
        )
        return dict(
            case_id=case.case_id, case_store=store, model_version=case.model_version,
            principal=identity, expected_case_version=case.version,
        )
    return prepare


class CapturingBedrockClient:
    def __init__(self):
        self.body = None

    def invoke_model(self, *, modelId, body):
        self.body = json.loads(body)
        response = {"content": [{"text": draft_text("A card purchase.")}]}
        return {"body": io.BytesIO(json.dumps(response).encode())}


def sensitive_transaction():
    return {
        "trans_num": "txn-private",
        "trans_date_trans_time": "2026-01-01T00:00:00Z",
        "cc_num": "4111111111111111",
        "first": "Alice",
        "last": "Sensitive",
        "gender": "F",
        "job": "Private Occupation",
        "street": "1 Secret Street",
        "city": "Private City",
        "state": "NL",
        "zip": "A1A1A1",
        "lat": 47.5615,
        "long": -52.7126,
        "merchant": "merchant_demo",
        "category": "shopping_net",
        "merch_lat": 48.0,
        "merch_long": -53.0,
        "amt": 100.0,
        "distance_km": 4.0,
        "night": 1,
        "card_mean_amt": 40.0,
        "amt_z_card": 2.1,
        "txns_24h": 3,
        "txns_7d": 7,
        "category_risk": 0.12,
    }


def test_narrative_projection_is_a_strict_allowlist():
    minimized = minimize_for_narrative(sensitive_transaction())
    assert set(minimized) == NARRATIVE_ALLOWLIST
    assert not (set(minimized) & PROHIBITED_EXTERNAL_FIELDS)
    assert minimized["cc_num"] == "**** **** **** 1111"


def test_only_the_leading_dataset_marker_is_removed_from_merchant_names():
    for raw, expected in (
        ("fraud_Merchant_12", "Merchant_12"),
        ("Merchant_12", "Merchant_12"),
        ("Shop_fraud_services", "Shop_fraud_services"),
        (None, None),
    ):
        txn = {"merchant": raw}
        assert minimize_for_narrative(txn)["merchant"] == expected
        assert txn["merchant"] == raw


def test_bedrock_uses_clean_merchant_and_accepts_its_own_prompt_facts_first_try(case_context):
    txn = {
        **sensitive_transaction(), "trans_num": "abcd1234567890123456efabcdefabcd",
        "merchant": "fraud_Merchant_12", "trans_date_trans_time": "2020-06-21 13:08:46",
        "category_risk": 0.00578941,
    }
    draft = draft_text(
        f"Transaction {txn['trans_num']} at Merchant_12 on June 21, 2020, "
        "at 1:08 p.m. had category risk 0.005789."
    )
    requests = []

    class EchoClient:
        def invoke_model(self, *, modelId, body):
            requests.append(json.loads(body))
            return {"body": io.BytesIO(json.dumps({"content": [{"text": draft}]}).encode())}

    result = sar_agent.generate_sar_narrative(
        txn, 0.1, 0.2, 0.3, 0.9, client=EchoClient(), **case_context(txn, 0.9),
    )
    assert result.report.ok and result.text == draft
    assert len(requests) == 1
    assert "fraud_" not in json.dumps(requests)
    prompt = requests[0]["messages"][0]["content"][0]["text"]
    assert "Merchant: Merchant_12 (Category: shopping_net)" in prompt
    assert "Transaction Category Risk: 0.005789" in prompt
    assert txn["merchant"] == "fraud_Merchant_12"


def test_bedrock_retries_when_amount_and_distance_are_swapped(case_context):
    requests = []
    drafts = iter(["Purchase of $4.00 at 100 km.", "Purchase of $100.00 at 4 km."])

    class DraftClient:
        def invoke_model(self, *, modelId, body):
            requests.append(json.loads(body))
            response = {"content": [{"text": draft_text(next(drafts))}]}
            return {"body": io.BytesIO(json.dumps(response).encode())}

    txn = sensitive_transaction()
    result = sar_agent.generate_sar_narrative(
        txn, None, None, None, 0.75, client=DraftClient(), **case_context(txn, 0.75),
    )
    assert result.report.ok and result.text == draft_text("Purchase of $100.00 at 4 km.")
    assert len(requests) == 2
    feedback = requests[1]["messages"][-1]["content"][0]["text"]
    assert "$4.00" in feedback and "distance" in feedback.lower()


def test_single_model_prompt_only_includes_the_calibrated_score(case_context):
    client = CapturingBedrockClient()
    txn = sensitive_transaction()
    sar_agent.generate_sar_narrative(
        txn, None, None, None, .75, client=client, **case_context(txn, .75),
    )
    prompt = client.body["messages"][0]["content"][0]["text"]
    assert "Calibrated single-model score: 0.7500" in prompt
    assert all(label not in prompt for label in ("Model 2", "Model 3", "Model 4", "Stacked ranking"))


def test_bedrock_request_excludes_direct_and_location_identifiers(case_context):
    client = CapturingBedrockClient()
    txn = sensitive_transaction()
    sar_agent.generate_sar_narrative(
        txn, 0.1, 0.2, 0.3, 0.9, client=client, **case_context(txn, 0.9),
    )
    serialized = json.dumps(client.body)
    for prohibited_value in (
        "Alice",
        "Sensitive",
        "Private Occupation",
        "1 Secret Street",
        "Private City",
        "A1A1A1",
        "47.5615",
        "-52.7126",
    ):
        assert prohibited_value not in serialized
    assert "1111" in serialized
    assert "4111111111111111" not in serialized


def test_log_redaction_removes_credentials_bearer_tokens_and_pan():
    message = (
        "key sk_live_supersecret Authorization: Bearer abc.def.ghi "
        "card 4111-1111-1111-1111"
    )
    redacted = redact_sensitive_text(message)
    assert "supersecret" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "4111-1111-1111-1111" not in redacted
    assert redacted.count("[REDACTED") >= 3


def test_only_the_supplied_hash_is_preserved_during_pan_redaction():
    reference = "abcd1234567890123456efabcdefabcd"
    other = "bbbb1234567890123456efabcdefabcd"
    pan = "4111111111111111"
    text = f"{pan} {reference} {pan} {other} api_key={reference}"
    result = redact_sensitive_text(text, transaction_id=reference)
    assert result.count(reference) == 1
    assert other not in result and pan not in result
    assert result.count("[REDACTED_PAN]") == 3
    assert "api_key=[REDACTED]" in result
    assert reference not in redact_sensitive_text(reference)
    assert pan not in redact_sensitive_text(pan, transaction_id=pan)


def test_allowed_fields_and_failed_responses_are_redacted_on_every_attempt(
    case_context, tmp_path,
):
    txn = {
        **sensitive_transaction(),
        "merchant": "fraud_Store 4111-1111-1111-1111\napi_key=hidden_value",
        "category": "shop 5555555555554444 Authorization: Bearer aa.bb.cc",
        "trans_num": "txn-4012888888881881",
    }
    context = case_context(txn, 0.9)
    requests = []

    class RefusalClient:
        def invoke_model(self, *, modelId, body):
            requests.append(body)
            text = "I cannot comply. 4000000000000002 api_key=response_secret"
            reply = {"content": [{"text": text}]}
            return {"body": io.BytesIO(json.dumps(reply).encode())}

    draft = sar_agent.generate_sar_narrative(
        txn, None, None, None, 0.9, client=RefusalClient(), **context,
    )
    assert len(requests) == 4
    assert not draft.report.ok
    with pytest.raises(sar_agent.DraftQuarantined):
        sar_agent.save_sar_report(
            txn, None, None, None, 0.9, draft.text, **context,
            evidence_store=EvidenceStore(tmp_path / "evidence"), archive_bucket="",
        )
    item, = context["case_store"].list_evidence(context["case_id"])
    assert item.evidence_type == "narrative_quarantine"
    artifact = Path(item.local_path).read_text(encoding="utf-8")
    for secret in (
        "4111-1111-1111-1111", "5555555555554444", "4012888888881881", "4000000000000002",
        "hidden_value", "aa.bb.cc", "response_secret",
    ):
        assert secret not in "".join(requests) + artifact + draft.text


@pytest.mark.parametrize("rejection, error", [
    ("missing", CaseNotFound), ("role", AuthorizationError), ("stale", ConcurrencyError),
    ("inactive", InvalidTransition), ("transaction", ValueError), ("model", ValueError),
    ("score", ValueError),
])
def test_rejected_case_does_not_create_or_invoke_provider(case_context, monkeypatch, rejection, error):
    txn = sensitive_transaction()
    context = case_context(txn, .9)
    if rejection == "missing":
        context["case_id"] = "unknown"
    elif rejection == "role":
        context["principal"] = local_development_principal(
            subject="model-reviewer", roles=[MODEL_GOVERNANCE_REVIEWER],
        )
    elif rejection == "stale":
        context["expected_case_version"] -= 1
    elif rejection == "inactive":
        context["case_id"] = context["case_store"].create_alert_case(
            trans_num="other", model_score=.9, threshold=.5, model_version="test-model",
        ).case_id
        context["expected_case_version"] = 1
    elif rejection == "transaction":
        txn["trans_num"] = "another-transaction"
    elif rejection == "model":
        context["model_version"] = "a-different-model"

    def forbidden(*args, **kwargs):
        pytest.fail("Provider client created before authorization")

    monkeypatch.setattr(sar_agent.boto3, "client", forbidden)
    with pytest.raises(error):
        sar_agent.generate_sar_narrative(
            txn, None, None, None, .91 if rejection == "score" else .9, **context,
        )


def test_case_change_stops_retries(case_context, tmp_path):
    txn = sensitive_transaction()
    context = case_context(txn, .9)
    attempts = []

    class ChangingCaseClient:
        def invoke_model(self, *, modelId, body):
            attempts.append(body)
            receipt = EvidenceStore(tmp_path / "evidence").preserve_text(
                case_id=context["case_id"], evidence_type="model_observation", content="update",
            )
            context["case_store"].attach_evidence(
                context["case_id"], receipt=receipt, expected_version=context["expected_case_version"],
            )
            return {"body": io.BytesIO(b'{"content":[{"text":null}]}')}

    with pytest.raises(ConcurrencyError):
        sar_agent.generate_sar_narrative(
            txn, None, None, None, .9, client=ChangingCaseClient(), **context,
        )
    assert len(attempts) == 1


def test_cli_never_calls_bedrock_for_an_unknown_case(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sar_agent, "_highest_risk_alert",
        lambda sample_size: (sensitive_transaction(), None, None, None, .9, 1, 1, "test-model"),
    )
    monkeypatch.setattr(
        sar_agent, "CaseStore",
        lambda principal: CaseStore(tmp_path / "cases.sqlite3", principal=principal),
    )
    monkeypatch.setattr(
        sar_agent.boto3, "client", lambda *args, **kwargs: pytest.fail("Unauthorized request"),
    )
    monkeypatch.setattr(sar_agent.sys, "argv", [
        "sar_agent.py", "--case-id", "missing", "--actor", "test-investigator",
        "--role", INVESTIGATOR, "--expected-case-version", "1",
    ])
    with pytest.raises(SystemExit, match="CaseNotFound"):
        sar_agent.main()


def test_optional_verifier_can_generate_with_a_disposable_case(monkeypatch):
    import numpy as np
    import pandas as pd
    from scripts import verify_pipeline

    data = pd.DataFrame([sensitive_transaction()])
    data.attrs.update(model_version="test-model", alert_threshold=0.8)
    monkeypatch.setattr(
        verify_pipeline, "_load_scored_test_sample",
        lambda: (data, np.array([.9]), None, None, None, np.array([True])),
    )
    provider = CapturingBedrockClient()
    monkeypatch.setattr(sar_agent.boto3, "client", lambda *args, **kwargs: provider)
    assert verify_pipeline.verify_sar_agent()
    assert provider.body is not None
