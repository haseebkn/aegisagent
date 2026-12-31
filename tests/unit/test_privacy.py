import io
import json
from types import SimpleNamespace

from scripts import sar_agent
from scripts.privacy import (
    NARRATIVE_ALLOWLIST,
    PROHIBITED_EXTERNAL_FIELDS,
    minimize_for_narrative,
    redact_sensitive_text,
)


class CapturingBedrockClient:
    def __init__(self):
        self.body = None

    def invoke_model(self, *, modelId, body):
        self.body = json.loads(body)
        response = {"content": [{"text": "WHO\nMasked cardholder"}]}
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


def test_bedrock_uses_clean_merchant_and_accepts_its_own_prompt_facts_first_try():
    txn = {
        **sensitive_transaction(), "trans_num": "abcd1234567890123456efabcdefabcd",
        "merchant": "fraud_Merchant_12", "trans_date_trans_time": "2020-06-21 13:08:46",
        "category_risk": 0.00578941,
    }
    draft = (
        f"Transaction {txn['trans_num']} at Merchant_12 on June 21, 2020, "
        "at 1:08 p.m. had category risk 0.005789."
    )
    requests = []

    class EchoClient:
        def invoke_model(self, *, modelId, body):
            requests.append(json.loads(body))
            return {"body": io.BytesIO(json.dumps({"content": [{"text": draft}]}).encode())}

    result = sar_agent.generate_sar_narrative(txn, 0.1, 0.2, 0.3, 0.9, client=EchoClient())
    assert result == draft
    assert len(requests) == 1
    assert "fraud_" not in json.dumps(requests)
    prompt = requests[0]["messages"][0]["content"][0]["text"]
    assert "Merchant: Merchant_12 (Category: shopping_net)" in prompt
    assert "Transaction Category Risk: 0.005789" in prompt
    assert txn["merchant"] == "fraud_Merchant_12"


def test_bedrock_retries_when_amount_and_distance_are_swapped():
    requests = []
    drafts = iter(["Purchase of $4.00 at 100 km.", "Purchase of $100.00 at 4 km."])

    class DraftClient:
        def invoke_model(self, *, modelId, body):
            requests.append(json.loads(body))
            response = {"content": [{"text": next(drafts)}]}
            return {"body": io.BytesIO(json.dumps(response).encode())}

    result = sar_agent.generate_sar_narrative(
        sensitive_transaction(), None, None, None, 0.75, client=DraftClient()
    )
    assert result == "Purchase of $100.00 at 4 km."
    assert len(requests) == 2
    feedback = requests[1]["messages"][-1]["content"][0]["text"]
    assert "$4.00" in feedback and "distance" in feedback.lower()


def test_single_model_prompt_only_includes_the_calibrated_score(monkeypatch):
    client = CapturingBedrockClient()
    monkeypatch.setattr(
        sar_agent, "check_narrative",
        lambda *args: SimpleNamespace(ok=True, summary=lambda: "fixture"),
    )
    sar_agent.generate_sar_narrative(sensitive_transaction(), None, None, None, .75, client=client)
    prompt = client.body["messages"][0]["content"][0]["text"]
    assert "Calibrated single-model score: 0.7500" in prompt
    assert all(label not in prompt for label in ("Model 2", "Model 3", "Model 4", "Stacked ranking"))


def test_bedrock_request_excludes_direct_and_location_identifiers(monkeypatch):
    client = CapturingBedrockClient()
    monkeypatch.setattr(
        sar_agent,
        "check_narrative",
        lambda *args: SimpleNamespace(ok=True, summary=lambda: "grounded"),
    )
    sar_agent.generate_sar_narrative(
        sensitive_transaction(), 0.1, 0.2, 0.3, 0.9, client=client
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
