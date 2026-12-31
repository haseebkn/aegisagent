"""Factual grounding checks for generated investigation narrative drafts.

The original guardrail screened a blacklist of hedging words. That is the wrong
control in two directions at once:

  * It is too strict. An STR documents *reasonable grounds to suspect*. Forcing
    "definitive" language pushes the model to assert as established fact things it
    cannot know, which is precisely the failure a compliance reviewer cares about.
  * It is too weak. It says nothing about whether the claims are true. Narratives
    passed the word filter while asserting a travel time between two locations the
    model was never given, and inventing arithmetic ("a velocity spike of 67% above
    the 24-hour rate") that compares a 7-day count against a 24-hour count.

This module checks the thing that actually matters: does every quantity in the
narrative trace back to the payload the model was handed, and does the narrative
avoid asserting facts about data that was never supplied?

The output is advisory and structured. Nothing here decides on its own to discard a
report -- see `docs/str-narrative-design.md` for why that matters.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime

from scripts.privacy import narrative_merchant

# Quantities in prose: 1,234.56 / $7,500.00 / 84.8% / -85.7476
_NUMBER_RE = re.compile(r"-?\$?\d+(?:,\d{3})*(?:\.\d+)?%?")

# Match labels immediately next to a quantity. A nearby label in another clause
# must not change the meaning of a figure, especially in comparisons.
_LINK = r"\b(?:\s+(?:is|was|of|for|at|totalled|totaled))?[\s:=]*$"
_DISTANCE = re.compile(r"\bdistance(?: from home)?" + _LINK, re.I)
_KILOMETRES = re.compile(r"\s*(?:kms?|kilomet(?:er|re)s?)\b", re.I)
_MEAN = re.compile(
    r"\b(?:mean|average)(?:\s+(?:card|transaction|purchase|amount|value|spend|size)){0,3}"
    + _LINK, re.I,
)
_PURCHASE = re.compile(r"\b(?:purchase|transaction|amount|spent|paid|charge)" + _LINK, re.I)
_CURRENCY = re.compile(r"(?:\b(?:USD|CAD)|\$)\s*$", re.I)
_NON_MONETARY = re.compile(r"\s*(?:times\b|[x×]|transactions?\b|standard deviations?\b)", re.I)
_DIFFERENCE = re.compile(r"\s+(?:above|below|more than|less than|higher than|lower than)\b", re.I)

# Sparkov transaction hashes and the IDs used by the fixture generator.
_REFERENCE_RE = re.compile(r"\b(?:[a-f0-9]{32}|[te]\d{8}|Merchant_\d+)\b", re.IGNORECASE)

# English month names in the drafting prompt should work regardless of host locale.
_MONTHS = {
    alias: number
    for number, name in enumerate(
        "january february march april may june july august september october november december".split(),
        start=1,
    )
    for alias in (name, name[:3])
}
_MONTHS["sept"] = 9
_MONTH = rf"(?:{'|'.join(_MONTHS)})\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_ISO_DATE = r"\d{4}-\d{2}-\d{2}"
_DATE_RE = re.compile(
    rf"\b(?:{_ISO_DATE}|(?:{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH}),?\s+\d{{4}})\b",
    re.IGNORECASE | re.ASCII,
)
_TIME_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([AP])\.?M\.?|Z)?(?!\w)", re.IGNORECASE
)

# Small integers used for list numbering, and constants that name the windows and
# frameworks this report is built on (24h, 7d, 5W+H). Matching these against the
# payload would produce noise, not signal.
_STRUCTURAL_PATTERN = re.compile(
    r"(?m)^\s*\d+[.)]\s+|\b(?:24\s*[- ]?\s*h(?:our)?s?|"
    r"(?:7|90)\s*[- ]?\s*d(?:ay)?s?|5W\+H|model\s+[234])\b",
    re.IGNORECASE,
)

# Assertions about data the pipeline does not carry. The model has no prior
# transaction, no device, no IP, no counterparty and no KYC record -- any claim
# about them is fabricated regardless of how confident it sounds.
_UNAVAILABLE_CLAIMS = [
    (r"\b(last|previous|prior|preceding)\s+(documented\s+)?(transaction|purchase|"
     r"activity|location)\b", "prior-transaction detail was not supplied"),
    (r"\b(physically )?impossible to (traverse|travel|reach)\b",
     "travel-time inference requires a prior location and timestamp that were not supplied"),
    (r"\b(ip address|device (id|fingerprint|identifier)|mac address|user agent)\b",
     "no device or network telemetry was supplied"),
    (r"\b(beneficial owner|kyc|know.your.customer|account opening|onboarding)\b",
     "no KYC or account-origination data was supplied"),
    (r"\b(other|related|linked)\s+account(s)?\b", "no counterparty or linked-account data was supplied"),
    (r"\b(chargeback|dispute|prior report|previously reported|earlier str|earlier sar)\b",
     "no case history was supplied"),
    (r"\b(customer (was|has been) contacted|confirmed with the (customer|cardholder))\b",
     "no customer contact record was supplied"),
]


@dataclass
class GroundingReport:
    grounded: list = field(default_factory=list)
    ungrounded: list = field(default_factory=list)
    unavailable_claims: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.ungrounded and not self.unavailable_claims

    def summary(self) -> str:
        if self.ok:
            return f"GROUNDED: all {len(self.grounded)} quantities trace to the payload."
        parts = []
        if self.ungrounded:
            parts.append(f"{len(self.ungrounded)} ungrounded quantity/quantities: "
                         + ", ".join(str(v) for v in self.ungrounded[:8]))
        if self.unavailable_claims:
            parts.append(f"{len(self.unavailable_claims)} claim(s) about unsupplied data: "
                         + "; ".join(r for _, r in self.unavailable_claims[:4]))
        return "UNGROUNDED -- " + " | ".join(parts)


def _parse(token: str):
    cleaned = token.replace("$", "").replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def allowed_values(txn, p_m2, p_m3, p_m4, meta_score):
    """Every quantity a narrative is entitled to state, given this payload."""
    vals = set()

    def add(v):
        if v is None:
            return
        try:
            f = float(v)
        except (TypeError, ValueError):
            return
        vals.add(round(f, 4))
        vals.add(round(f, 2))
        vals.add(round(f, 1))
        vals.add(float(round(f)))
        vals.add(abs(round(f, 2)))

    numeric_fields = [
        'amt', 'distance_km', 'card_mean_amt', 'amt_z_card',
        'txns_24h', 'txns_7d', 'category_risk', 'night',
    ]
    for f in numeric_fields:
        add(txn.get(f))

    # The masked card suffix is the one PAN fragment a narrative may cite.
    cc = txn.get('cc_num')
    if cc is not None:
        digits = "".join(ch for ch in str(cc) if ch.isdigit())
        if len(digits) >= 4:
            add(int(digits[-4:]))

    # Model outputs, as probabilities and as percentages.
    for score in (p_m2, p_m3, p_m4, meta_score):
        if score is None:
            continue
        add(score)
        add(score * 100)

    # The prompt renders category risk to six places, unlike the four-place scores.
    risk = txn.get("category_risk")
    if risk is not None:
        vals.add(round(float(risk), 6))
        add(float(risk) * 100)

    # Ratios a narrative may legitimately derive from two supplied figures.
    amt, mean_amt = txn.get('amt'), txn.get('card_mean_amt')
    if amt and mean_amt:
        ratio = float(amt) / float(mean_amt)
        add(ratio)
        add(ratio * 100)
        add((ratio - 1.0) * 100)          # "1,442% above the cardholder's mean"
        add(float(amt) - float(mean_amt))
    return vals


def _matches_measurement(match, value, txn):
    """Constrain the general allowlist when a unit or label identifies a field."""
    token = match[0]
    before = match.string[max(0, match.start() - 80):match.start()]
    after = match.string[match.end():match.end() + 48]
    currency = _CURRENCY.search(before)
    money = "$" in token or currency is not None or bool(re.match(r"\s*(?:dollars?|CAD|USD)\b", after, re.I))
    if currency:
        before = before[:currency.start()]

    # A rounded whole kilometre can be valid where the same figure printed
    # to two decimal places would claim more precision than the source allows.
    places = len(token.partition(".")[2])

    def matches(source):
        return source is not None and value == round(float(source), places)

    if _KILOMETRES.match(after) or _DISTANCE.search(before):
        return not money and not token.endswith("%") and matches(txn.get("distance_km"))
    if token.endswith("%") or (not money and _NON_MONETARY.match(after)):
        return True  # Percentages, ratios and counts use the general allowlist.

    amount, mean = txn.get("amt"), txn.get("card_mean_amt")
    if money and (_DIFFERENCE.match(after) or re.search(r"\b(?:by|difference of)\s*$", before, re.I)):
        return amount is not None and mean is not None and matches(abs(float(amount) - float(mean)))
    label = re.sub(r"^\s+(?:is|was)\s+(?:the\s+)?", " ", after, flags=re.I)
    if _MEAN.search(before) or re.match(r"\s+(?:mean|average)\b", label, re.I):
        return matches(mean)
    if _PURCHASE.search(before) or re.match(r"\s+(?:purchase|transaction|charge|spent|paid)\b", label, re.I):
        return matches(amount)
    if money:
        return matches(amount) or matches(mean)
    return True


def _check_references(text, txn, report):
    # Remove only complete, literal references. A digit inside a name must not
    # become an allowed quantity elsewhere, and figures like 765km still count.
    reference = txn.get("trans_num")
    if isinstance(reference, str) and reference.strip():
        text = re.sub(rf"(?<![\w$]){re.escape(reference)}(?!\w|%|[.,]\d)", " ", text)
    merchant = txn.get("merchant")
    if isinstance(merchant, str):
        # A direct caller may supply the original row instead of the projection.
        name = narrative_merchant(merchant)
        if re.search(r"\d|\bfraud_", name, re.IGNORECASE):
            text = re.sub(rf"(?<![\w$]){re.escape(name)}(?!\w|%|[.,]\d)", " ", text)
    if re.search(r"\bfraud_", text, re.IGNORECASE):
        report.unavailable_claims.append((
            "merchant prefix", "a dataset marker does not provide evidence of merchant risk",
        ))
    if _REFERENCE_RE.search(text):
        report.unavailable_claims.append((
            "transaction or merchant identifier", "the identifier differs from the supplied record",
        ))
        text = _REFERENCE_RE.sub(" ", text)
    return text


def _matches_date(match, timestamp):
    token = match[0]
    if "-" in token:
        return token == timestamp.date().isoformat()
    first, second, year = token.lower().replace(".", "").replace(",", "").split()
    month, day = (second, first) if first[0].isdigit() else (first, second)
    day = re.sub(r"(?:st|nd|rd|th)$", "", day)
    return (
        int(year) == timestamp.year and _MONTHS[month] == timestamp.month
        and int(day) == timestamp.day
    )


def _matches_time(match, timestamp):
    hour, minute, second, period = match.groups()
    hour = int(hour)
    if period:
        if not 1 <= hour <= 12:
            return False
        hour = hour % 12 + (12 if period.upper() == "P" else 0)
    return (
        hour == timestamp.hour and int(minute) == timestamp.minute
        and (second is None or int(second) == timestamp.second)
    )


def check_narrative(narrative, txn, p_m2, p_m3, p_m4, meta_score):
    """Return a GroundingReport for one generated narrative."""
    report = GroundingReport()
    if not isinstance(narrative, str) or not narrative.strip():
        report.unavailable_claims.append(("empty narrative", "no draft content was supplied"))
        return report
    allowed = allowed_values(txn, p_m2, p_m3, p_m4, meta_score)
    scrubbed = _check_references(narrative, txn, report)

    # Ignore numbers inside legal citations, which name statutes rather than facts.
    scrubbed = re.sub(r"\b(section|s\.|subsection|part|paragraph)\s*[\d.()]+",
                      " ", scrubbed, flags=re.IGNORECASE)
    scrubbed = re.sub(r"\bPCMLTFA[\s,]*[\d.()]*", " PCMLTFA ", scrubbed, flags=re.IGNORECASE)

    # Match ordered dates and times, including the correct AM/PM period. A set of
    # timestamp components falsely accepted swapped month/day and morning/night.
    scrubbed = re.sub(rf"(?<={_ISO_DATE})T(?=\d{{2}}:)", " ", scrubbed)
    try:
        timestamp = datetime.fromisoformat(str(txn.get("trans_date_trans_time", "")))
    except ValueError:
        timestamp = None
    for pattern, matches in ((_DATE_RE, _matches_date), (_TIME_RE, _matches_time)):
        for match in pattern.finditer(scrubbed):
            if timestamp is not None and matches(match, timestamp):
                report.grounded.append(match[0])
            else:
                report.ungrounded.append(match[0])
        scrubbed = pattern.sub(" ", scrubbed)
    scrubbed = _STRUCTURAL_PATTERN.sub(" ", scrubbed)

    for match in _NUMBER_RE.finditer(scrubbed):
        token = match[0]
        value = _parse(token)
        if value is None:
            continue
        # The allowlist already includes the permitted rounded values. A tolerance
        # of 1e-6 would also admit a different last digit of a six-place risk.
        if value in allowed and _matches_measurement(match, value, txn):
            report.grounded.append(token)
        else:
            report.ungrounded.append(token)

    for pattern, reason in _UNAVAILABLE_CLAIMS:
        m = re.search(pattern, narrative, re.IGNORECASE)
        if m:
            report.unavailable_claims.append((m.group(0), reason))

    return report


def correction_prompt(report):
    """Feedback handed back to the model when grounding fails."""
    lines = ["The previous narrative failed factual grounding review. Correct it."]
    if report.ungrounded:
        lines.append(
            f"Check these quantities against the supplied facts: {', '.join(report.ungrounded[:10])}. "
            "Match each figure to its field and unit. Keep the purchase amount, card mean "
            "and distance in kilometres distinct. Remove unsupported figures. Do not compute "
            "comparisons between measurements taken over different time windows.")
    if report.unavailable_claims:
        for phrase, reason in report.unavailable_claims[:5]:
            lines.append(f'Remove the claim "{phrase}": {reason}.')
    lines.append(
        "State only what the supplied data supports. Where the data grounds suspicion "
        "without establishing a fact, say so plainly -- an STR documents reasonable "
        "grounds to suspect, not proven conclusions.")
    return "\n".join(lines)
