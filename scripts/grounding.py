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
_DISTANCE = re.compile(r"\bdistance(?: from home)?(?:\s*\(km\))?" + _LINK, re.I)
_KILOMETRES = re.compile(r"\s*(?:kms?|kilomet(?:er|re)s?)\b", re.I)
_OTHER_UNITS = re.compile(r"\s*(?:miles?|mi|meters?|metres?|feet|euros?|pounds?|EUR|GBP)\b", re.I)
_MEAN = re.compile(
    r"\b(?:mean|average)(?:\s+(?:card|transaction|purchase|amount|value|spend|size)){0,4}"
    + _LINK, re.I,
)
_PURCHASE = re.compile(
    r"\b(?:purchase|transaction|amount|spent|paid|charge|cost|total|priced)" + _LINK, re.I)
_CURRENCY = re.compile(r"(?:\b(?:USD|CAD)|\$)\s*$", re.I)
_DIFFERENCE = re.compile(r"\s+(above|below|more than|less than|higher than|lower than)\b", re.I)
_DIFFERENCE_BY = re.compile(
    r"\b(exceed(?:ed|s)?|above|below|higher than|lower than|less than|more than|"
    r"fell short of)\b[^.,;:\n\d]{0,50}\s+by\s*$", re.I,
)
_WINDOW = r"(24[\s-]*h(?:our)?s?|7[\s-]*d(?:ay)?s?)\b"
_COUNT = r"(?:card\s+)?(?:transactions?|purchases?|payments?|txns?)"
_WINDOW_BEFORE = re.compile(
    rf"\b{_WINDOW}(?:\s+{_COUNT})?(?:\s+(?:velocity|count|total))?" + _LINK, re.I)
_WINDOW_AFTER = re.compile(
    rf"\s*(?:{_COUNT}\s*)?(?:in|over|within|during|for|/)\s*(?:the\s+)?"
    rf"(?:(?:last|past|preceding|previous)\s+)?{_WINDOW}", re.I)
_COMPONENT_SCORE = re.compile(
    r"\b(?:model\s+([234])(?:\s*\(\w+\))?|(geographic|category|velocity)(?:\s+model)?)"
    r"(?:\s+(?:score|probability))?" + _LINK, re.I)
_CATEGORY_RISK = re.compile(r"\bcategory[ -]risk(?:\s+score)?" + _LINK, re.I)
_SCORE = re.compile(r"\b(?:score|probability)" + _LINK, re.I)
_Z_SCORE = re.compile(r"\bz[ -]?score" + _LINK, re.I)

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
    rf"(?m)^\s*\d+[.)]\s+|\b(?:{_WINDOW}|90[\s-]*d(?:ay)?s?|5W\+H|model\s+[234])\b",
    re.IGNORECASE,
)

_SECTIONS = ("WHO", "WHAT", "WHEN", "WHERE", "WHY", "HOW")
_HEADING = re.compile(
    rf"^[ \t#]*(?:\d+[.)][ \t]*)?({'|'.join(_SECTIONS)})[ \t]*(?:[:—–-][ \t]*|$)",
    re.I | re.M,
)
_RGS = r"(?:RGS|reasonable[ -]grounds[ -]to[ -]suspect)(?:\s+(?:threshold|standard))?"
_REPORT = r"(?:STR|SAR|suspicious transaction report|suspicious activity report)"
_PROHIBITED_DRAFT = [
    (rf"\b{_RGS}\s+(?:(?:is|are|was|were|has|have|been|not)\s+)*"
     rf"(?:reached|met|satisfied|established|confirmed|exists?)\b|"
     rf"\b(?:meets?|met|reaches?|satisfies|establishes|constitutes)\s+(?:the\s+)?{_RGS}\b",
     "Leave the RGS determination to an authorized reviewer."),
    (rf"\b(?:{_REPORT}|filing|submission)\s+(?:(?:is|was|has been|must be|should be|not)\s+)*"
     rf"(?:filed|submitted|required|necessary|mandatory|recommended|warranted)\b|"
     rf"\b(?:file|submit|filing|submitting)\s+(?:(?:a|an|the|this)\s+)?{_REPORT}\b|"
     r"\b(?:recommend(?:ed|s)?|requires?|warrants?)\s+(?:a\s+)?filing\b",
     "Remove filing instructions, recommendations and claims of submission."),
    (r"\b(?:I|we)\s+(?:cannot|can['’]t|won['’]t|(?:am|are)\s+unable\s+to)\b|"
     r"\b(?:unable to|cannot)\s+(?:provide|generate|draft|assist|help|comply)\b",
     "Return the requested draft instead of a refusal."),
]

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
    draft_issues: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.ungrounded or self.unavailable_claims or self.draft_issues)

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
        parts.extend(self.draft_issues)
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
        vals.add(round(f, 3))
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
        add(abs(ratio - 1.0) * 100)       # "1,442% above the cardholder's mean"
        add(abs(float(amt) - float(mean_amt)))
    return vals


def _matches_measurement(match, value, txn, scores):
    """Constrain the general allowlist when a unit or label identifies a field."""
    token = match[0]
    before = match.string[max(0, match.start() - 100):match.start()]
    after = match.string[match.end():match.end() + 80]
    currency = _CURRENCY.search(before)
    unit = re.match(r"\s*(?:dollars?|CAD|USD)\b", after, re.I)
    money = "$" in token or currency is not None or unit is not None
    if currency:
        before = before[:currency.start()]
    if unit:
        after = after[unit.end():]
    percent = token.endswith("%")
    if (money and percent) or _OTHER_UNITS.match(after) or re.search(r"(?:[€£]|\bEUR|\bGBP)\s*$", before):
        return False

    # A rounded whole kilometre can be valid where the same figure printed
    # to two decimal places would claim more precision than the source allows.
    places = len(token.rstrip("%").partition(".")[2])

    def matches(source):
        return source is not None and value == round(float(source), places)

    def matches_score(source):
        return not money and source is not None and matches(float(source) * (100 if percent else 1))

    window = _WINDOW_BEFORE.search(before) or _WINDOW_AFTER.match(after)
    if window or re.match(r"\s+(?:card\s+)?(?:transactions|purchases|payments|txns)\b", after, re.I):
        counts = (txn.get("txns_24h"), txn.get("txns_7d"))
        if window:
            counts = (counts[0 if window[1].startswith("24") else 1],)
        return not money and not percent and any(matches(count) for count in counts)
    if _CATEGORY_RISK.search(before):
        return matches_score(txn.get("category_risk"))
    if _Z_SCORE.search(before):
        return not money and not percent and matches(txn.get("amt_z_card"))
    component = _COMPONENT_SCORE.search(before)
    if component:
        index = (int(component[1]) - 2 if component[1] else
                 ("geographic", "category", "velocity").index(component[2].lower()))
        return matches_score(scores[index])
    if _SCORE.search(before) or re.match(r"\s+(?:model |risk |ranking )?score\b", after, re.I):
        return matches_score(scores[-1])

    label = re.sub(r"^\s+(?:is|was)\s+(?:the\s+)?", " ", after, flags=re.I)
    purchase = _PURCHASE.search(before) or re.match(r"\s+(?:purchase|transaction|charge|spent|paid)\b", label, re.I)
    average = _MEAN.search(before) or re.match(r"\s+(?:mean|average)\b", label, re.I)
    if _KILOMETRES.match(after) or _DISTANCE.search(before):
        return not (money or percent or average) and matches(txn.get("distance_km"))
    amount, mean = txn.get("amt"), txn.get("card_mean_amt")
    if re.match(r"\s*(?:times\b|[x×])", after, re.I):
        return not (money or percent) and amount is not None and bool(mean) and matches(float(amount) / float(mean))
    deviations = re.match(r"\s+standard deviations?\b", after, re.I)
    if deviations:
        direction = _DIFFERENCE.match(after[deviations.end():])
        z = txn.get("amt_z_card")
        if z is None or money or percent:
            return False
        return matches(-float(z) if direction and direction[1].lower() == "below" else z)
    preceding = _DIFFERENCE_BY.search(before)
    direction = preceding or _DIFFERENCE.match(after)
    if direction or re.search(r"\bdifference of\s*$", before, re.I):
        if amount is None or mean is None or value < 0:
            return False
        left, right = float(amount), float(mean)
        subject = before[:preceding.start()] if preceding else before
        if _MEAN.search(subject):
            left, right = right, left
        delta = left - right
        if not direction:
            delta = abs(delta)
        elif direction[1].lower() in {"below", "less than", "lower than", "fell short of"}:
            delta = -delta
        if percent:
            return right != 0 and matches(delta / right * 100)
        return matches(delta)
    if average:
        return not percent and matches(mean)
    if purchase:
        return not percent and matches(amount)
    if money:
        return matches(amount) or matches(mean)
    if percent:
        return any(matches_score(score) for score in (*scores, txn.get("category_risk"))) or (
            amount is not None and bool(mean) and matches(float(amount) / float(mean) * 100))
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


def check_narrative(narrative, txn, p_m2, p_m3, p_m4, meta_score, *, require_sections=False):
    """Check individual claims, or a complete 5W+H response when generating or saving."""
    report = GroundingReport()
    if not isinstance(narrative, str) or not narrative.strip():
        report.unavailable_claims.append(("empty narrative", "no draft content was supplied"))
        return report
    # Check the rendered wording. Preserve underscores in fixture names and the
    # original, redacted draft in evidence. Only remove emphasis and code markers.
    text = re.sub(r"[*`]+", "", narrative.replace("\\$", "$").replace("\r\n", "\n"))
    text = re.sub(r"(?<!\w)(_{1,2})(\S.*?)(?<!\s)\1(?!\w)", r"\2", text)
    if require_sections:
        headings = list(_HEADING.finditer(text))
        names = tuple(heading[1].upper() for heading in headings)
        ends = [heading.start() for heading in headings[1:]] + [len(text)]
        if names != _SECTIONS or any(
            not re.search(r"[a-zA-Z]", text[heading.end():end])
            for heading, end in zip(headings, ends)
        ):
            report.draft_issues.append("Provide all six nonempty sections in order: WHO, WHAT, WHEN, WHERE, WHY, HOW.")
    # Asking a reviewer whether the threshold is met makes no determination.
    claims = re.sub(rf"\bwhether\s+(?:the\s+)?{_RGS}\b", "whether the threshold", text, flags=re.I)
    for pattern, instruction in _PROHIBITED_DRAFT:
        if re.search(pattern, claims, re.I):
            report.draft_issues.append(instruction)
    scores = (p_m2, p_m3, p_m4, meta_score)
    allowed = allowed_values(txn, *scores)
    scrubbed = _check_references(text, txn, report)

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
    # Keep window and model labels visible for the adjacent value, skipping
    # only the numbers that name the window/model itself.
    structural = {
        number.span() for label in _STRUCTURAL_PATTERN.finditer(scrubbed)
        for number in _NUMBER_RE.finditer(scrubbed, label.start(), label.end())
    }

    for match in _NUMBER_RE.finditer(scrubbed):
        if match.span() in structural:
            continue
        token = match[0]
        value = _parse(token)
        if value is None:
            continue
        # The allowlist already includes the permitted rounded values. A tolerance
        # of 1e-6 would also admit a different last digit of a six-place risk.
        if value in allowed and _matches_measurement(match, value, txn, scores):
            report.grounded.append(token)
        else:
            report.ungrounded.append(token)

    for pattern, reason in _UNAVAILABLE_CLAIMS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            report.unavailable_claims.append((m.group(0), reason))

    return report


def correction_prompt(report):
    """Feedback handed back to the model when grounding fails."""
    lines = ["The previous narrative failed factual grounding review. Correct it."]
    lines.extend(report.draft_issues)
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
