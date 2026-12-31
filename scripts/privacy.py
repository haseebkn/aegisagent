"""Data-minimization and secret-redaction controls for external and log boundaries."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from scripts.pii import mask_pan


# Only these transaction facts may cross the external narrative-model boundary.
NARRATIVE_ALLOWLIST = frozenset(
    {
        "trans_num",
        "trans_date_trans_time",
        "cc_num",
        "merchant",
        "category",
        "amt",
        "distance_km",
        "night",
        "card_mean_amt",
        "amt_z_card",
        "txns_24h",
        "txns_7d",
        "category_risk",
    }
)

# These direct/quasi-identifiers must never enter the external narrative prompt.
PROHIBITED_EXTERNAL_FIELDS = frozenset(
    {
        "first",
        "last",
        "gender",
        "job",
        "dob",
        "street",
        "city",
        "state",
        "zip",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
    }
)

_SECRET_PATTERNS = (
    re.compile(r"(?:sk|pk)_(?:test|live)_[A-Za-z0-9_-]+\b"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(
        r"(?i)((?:aws_secret_access_key|aws_session_token|secret_access_key|api_key)"
        r"\s*[=:]\s*['\"]?)[^\s'\",;]+"
    ),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._~+/-]+=*"),
)
_PAN_PATTERN = re.compile(r"(?<!\d)\d(?:[ -]?\d){11,18}(?!\d)")


def narrative_merchant(value: str) -> str:
    # Sparkov adds this marker to every merchant, including legitimate purchases.
    # Preserve the source key for feature lookups and remove it only in the draft.
    return value.removeprefix("fraud_")


def minimize_for_narrative(transaction: Mapping[str, Any]) -> dict[str, Any]:
    """Return a strict allowlist projection for an external narrative provider."""
    facts = {key: transaction.get(key) for key in NARRATIVE_ALLOWLIST}
    facts["cc_num"] = mask_pan(facts["cc_num"])
    if isinstance(facts["merchant"], str):
        facts["merchant"] = narrative_merchant(facts["merchant"])
    # Even an allowed field can carry a PAN or credential in its value. Preserve
    # an exact Sparkov hash only in its own field, never as an arbitrary alias.
    for key, value in facts.items():
        if value is not None and (isinstance(value, str) or key in {
            "trans_num", "merchant", "category", "trans_date_trans_time",
        }):
            reference = value if key == "trans_num" else None
            facts[key] = " ".join(redact_sensitive_text(value, transaction_id=reference).split())
    return facts


def redact_sensitive_text(value: object, *, transaction_id: str | None = None) -> str:
    """Best-effort defense for error/log messages; never a substitute for no logging."""
    text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda match: (match.group(1) if match.lastindex else "") + "[REDACTED]",
            text,
        )
    # Some Sparkov hashes contain 12–19 consecutive digits. Only exempt a whole
    # reference supplied by the case, after redacting credentials. Generic logs
    # and other identifiers continue to receive the full PAN check.
    if isinstance(transaction_id, str) and re.fullmatch(r"[a-fA-F0-9]{32}", transaction_id):
        parts = re.split(rf"\b{transaction_id}\b", text)
        return transaction_id.join(_PAN_PATTERN.sub("[REDACTED_PAN]", part) for part in parts)
    return _PAN_PATTERN.sub("[REDACTED_PAN]", text)


def safe_error_message(exc: BaseException) -> str:
    """Expose an error category and redacted text without traceback or credentials."""
    return f"{type(exc).__name__}: {redact_sensitive_text(exc)}"
