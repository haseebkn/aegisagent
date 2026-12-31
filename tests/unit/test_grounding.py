"""Factual grounding checks for generated STR narratives.

The regression cases below are drawn from narratives this pipeline actually
produced -- both the hallucinations that the old word-blacklist let through, and the
legitimate phrasings that early versions of the checker wrongly rejected.
"""
import pytest

from scripts.grounding import check_narrative, correction_prompt

TXN = {
    'trans_num': 'TXN_TEST',
    'cc_num': 571844099986,
    'amt': 993.55,
    'distance_km': 39.93,
    'card_mean_amt': 64.42,
    'card_std_amt': 107.48,
    'amt_z_card': 8.64,
    'txns_24h': 6,
    'txns_7d': 27,
    'category_risk': 0.015,
    'trans_date_trans_time': '2020-06-30 23:04:32',
}
SCORES = (0.9999, 0.9999, 1.0000, 0.9868)


def check(text):
    return check_narrative(text, TXN, *SCORES)


def test_payload_figures_are_grounded():
    r = check("The transaction totalled $993.55 against a mean of $64.42.")
    assert r.ok, r.summary()
    assert len(r.grounded) >= 2


@pytest.mark.parametrize("draft", [
    "The purchase of $993.55 occurred 39.93 km from home, against a 90-day average of $64.42.",
    "A $993.55 purchase was 39.9 kilometres away. The card mean was $64.42.",
    "Amount: $993.55. Distance from home: 39.93km. Card Mean Transaction: $64.42.",
    "The amount was $929.13 above the mean.",
    "The purchase exceeded the card mean by $929.13.",
    "The amount was 8.64 standard deviations above the mean.",
    "The $64.42 average was exceeded by a $993.55 transaction.",
    "$993.55 was the purchase amount. $64.42 was the average.",
])
def test_money_and_distance_in_context(draft):
    report = check(draft)
    assert report.ok, report.summary()


@pytest.mark.parametrize("draft, misplaced", [
    ("The purchase of $39.93 occurred 993.55 km from home.", ["$39.93", "993.55"]),
    ("The purchase of $64.42 exceeded the 90-day average of $993.55.", ["$64.42", "$993.55"]),
    ("The cardholder spent $39.93.", ["$39.93"]),
    ("Amount: 39.93. Distance from home: 993.55.", ["39.93", "993.55"]),
    ("A $64.42 purchase was 993.55 kilometers away.", ["$64.42", "993.55"]),
    ("The 90-day mean transaction amount was $993.55.", ["$993.55"]),
    ("Recorded 64.42km away.", ["64.42"]),
    ("The merchant was 6 km away.", ["6"]),
    ("The figure was $39.93.", ["$39.93"]),
    ("The transaction was CAD 39.93.", ["39.93"]),
    ("$64.42 was the purchase amount. $993.55 was the average.", ["$64.42", "$993.55"]),
    ("The amount was $993.55 above the mean.", ["$993.55"]),
])
def test_real_figures_used_for_the_wrong_measurement_fail(draft, misplaced):
    report = check(draft)
    assert not report.ok
    assert report.ungrounded == misplaced


def test_matching_values_are_valid_but_missing_fields_and_precision_collisions_fail():
    txn = {**TXN, "amt": 39.93}
    assert check_narrative("A $39.93 purchase 39.93km away.", txn, *SCORES).ok
    txn["distance_km"] = 39.934
    assert check_narrative("39.93 km away.", txn, *SCORES).ok
    assert not check_narrative("40.00 km away.", {**txn, "amt": 40}, *SCORES).ok
    del txn["distance_km"]
    assert not check_narrative("39.93 km away.", txn, *SCORES).ok


def test_derived_ratio_is_grounded():
    # 993.55 / 64.42 = 15.42x, and 1442% above the mean. Both are legitimate.
    r = check("The amount is 15.42 times the cardholder mean, 1442% above it.")
    assert r.ok, r.summary()


def test_invented_figure_is_flagged():
    r = check("This represents a velocity spike of 67% above the 24-hour rate.")
    assert not r.ok
    assert any("67" in v for v in r.ungrounded)


def test_travel_time_claim_is_flagged():
    r = check("This distance is physically impossible to traverse between the "
              "cardholder's last documented transaction location and the merchant.")
    assert not r.ok
    assert len(r.unavailable_claims) >= 1


def test_linked_account_claim_is_flagged():
    r = check("Comparison against 3 linked accounts confirms layering.")
    assert not r.ok
    assert any("account" in phrase.lower() for phrase, _ in r.unavailable_claims)


def test_device_telemetry_claim_is_flagged():
    r = check("The originating IP address matches a known proxy range.")
    assert not r.ok


def test_masked_pan_suffix_is_not_a_false_positive():
    r = check("Conducted using credit card ending in 9986.")
    assert r.ok, r.summary()


def test_iso_date_is_not_parsed_as_negative_numbers():
    r = check("The transaction settled on 2020-06-30 at 23:04:32 UTC.")
    assert r.ok, r.summary()


def test_twelve_hour_clock_rendering_is_grounded():
    # 23:04 legitimately renders as 11:04 PM.
    r = check("The transaction occurred at 11:04 PM.")
    assert r.ok, r.summary()


@pytest.mark.parametrize("text", [
    "June 21, 2020, at 13:08:46 (1:08 p.m., daytime hours).",
    "Jun. 21, 2020 at 1:08 PM",
    "21 June 2020 at 1:08:46pm",
    "2020-06-21T13:08:46",
])
def test_draft_timestamp_renderings_are_grounded(text):
    txn = {**TXN, "trans_date_trans_time": "2020-06-21 13:08:46"}
    report = check_narrative(text, txn, *SCORES)
    assert report.ok, report.summary()
    assert len(report.grounded) >= 2


@pytest.mark.parametrize("text", [
    "July 30, 2020", "June 6, 2020", "June 30, 2021", "31 Jun 2020",
    "2020-30-06", "11:04 a.m.", "11:04:33 p.m.", "23:04 PM", "23:05",
    "June 30, 2020 at 11:04 p.m. for $987.65",
])
def test_bad_dates_times_and_adjacent_amounts_are_not_grounded(text):
    assert not check(text).ok


def test_dates_require_a_valid_source_timestamp():
    for source in (None, "not a timestamp"):
        txn = {**TXN, "trans_date_trans_time": source}
        report = check_narrative("June 30, 2020 at 11:04 p.m.", txn, *SCORES)
        assert len(report.ungrounded) == 2


@pytest.mark.parametrize("reference,merchant", [
    ("2da90c7d74bd46a0caf3777415b3ebd3", "Books (Store 42)"),
    ("e00000083", "Merchant_12"),
])
def test_exact_references_and_prompt_precision_do_not_hide_invented_values(reference, merchant):
    txn = {**TXN, "trans_num": reference, "merchant": merchant, "category_risk": 0.00578941}
    text = f"Transaction {reference} at {merchant} had category risk 0.005789."
    report = check_narrative(text, txn, *SCORES)
    assert report.ok, report.summary()
    assert "0.005789" in report.grounded
    for extra in ("$765.43", "0.005790", "0.005799", "765km", "67%", "42"):
        assert not check_narrative(f"{text} Also {extra}.", txn, *SCORES).ok


def test_changed_identifiers_do_not_match_even_when_digits_equal_allowed_quantities():
    txn = {**TXN, "trans_num": "e00000083", "merchant": "Merchant_12"}
    for text in ("Transaction e00000006", "Merchant_123", "Transaction " + "f" * 32):
        assert not check_narrative(text, txn, *SCORES).ok


def test_merchant_prefix_is_not_a_risk_signal():
    report = check('The merchant name prefix "fraud_" indicates elevated risk.')
    assert not report.ok
    assert "merchant" in correction_prompt(report).lower()
    assert check("The fraud score merits further assessment.").ok


def test_original_row_and_cleaned_merchant_have_the_same_grounding_result():
    for merchant in ("fraud_Merchant_12", "Merchant_12"):
        txn = {**TXN, "merchant": merchant}
        assert check_narrative("Purchase at Merchant_12.", txn, *SCORES).ok
        assert not check_narrative("Suspicious name fraud_Merchant_12.", txn, *SCORES).ok


def test_statutory_citation_is_not_treated_as_a_claim():
    r = check("Filed under the PCMLTFA, section 7, per FINTRAC guidance.")
    assert r.ok, r.summary()


def test_list_numbering_is_structural():
    r = check("1. Amount anomaly.\n2. Velocity observation.\n3. Category risk.")
    assert r.ok, r.summary()


def test_correction_prompt_names_the_problems():
    r = check("A spike of 67% versus the cardholder's previous transaction location.")
    prompt = correction_prompt(r)
    assert "67" in prompt
    assert "reasonable grounds to suspect" in prompt.lower()


@pytest.mark.parametrize("draft, valid", [
    ("**Amount**: **912.45**. Distance: **78.31** km.", True),
    ("The amount was **78.31**, distance **912.45** km.", False),
    ("The amount was __78.31__, distance __912.45__ km.", False),
    ("The transaction was **$64.20**, with an average of **$912.45**.", False),
    ("The average purchase amount was **$64.20**.", True),
    ("The amount was $848.25 above the mean.", True),
    ("The amount was $848.25 below the mean.", False),
    ("The purchase was 848.25 dollars lower than the average.", False),
    ("The purchase fell short of the mean by $848.25.", False),
    ("The average was $848.25 below the purchase.", True),
    ("The average exceeded the transaction amount by $848.25.", False),
    ("Distance from home: $78.31.", False),
    ("Recorded 78.31 miles from home.", False),
    ("Recorded 78.31 kilometers from home.", True),
    ("The purchase was 78.31 times the average.", False),
    ("**27** transactions in **24 hours** and **3** transactions in **7 days**.", False),
    ("3 transactions over the past 24 hours and 27 in the last 7 days.", True),
    ("24-hour transaction count: 27. 7-day transaction count: 3.", False),
    ("Card 24h Transaction Velocity: 3. Card 7d Transaction Velocity: 27.", True),
    ("Transaction category risk: 0.015. Model score: 98.68%.", True),
    ("The model score is 78.31%.", False),
    ("The model score is 0.015.", False),
    ("The category risk score is 0.9868.", False),
    ("A z-score of 0.9868.", False),
    ("Model 2 (Geographic) score: 0.9999. Model 4 (Velocity) score: 1.", True),
    ("Model 2 (Geographic) score: 0.9868.", False),
    ("Model 4 score: 0.9999.", False),
])
def test_contextual_measurements(draft, valid):
    txn = {**TXN, "amt": 912.45, "distance_km": 78.31, "card_mean_amt": 64.20, "txns_24h": 3}
    report = check_narrative(draft, txn, *SCORES)
    assert report.ok is valid, report.summary()


def test_direction_reverses_when_purchase_is_smaller_than_mean():
    txn = {**TXN, "amt": 25, "card_mean_amt": 100, "amt_z_card": -2}
    for correct, incorrect in [
        ("$75 below the average", "$75 above the average"),
        ("75% below the mean", "75% above the mean"),
        ("2 standard deviations below the mean", "2 standard deviations above the mean"),
    ]:
        assert check_narrative(correct, txn, *SCORES).ok
        assert not check_narrative(incorrect, txn, *SCORES).ok


@pytest.mark.parametrize("text", [
    None, "", "I cannot help with this request.", "I'm unable to draft this report.",
    "RGS has been reached. An STR must be filed.", "The RGS threshold has not been met.",
    "This transaction meets the reasonable grounds to suspect threshold.",
    "An STR should be filed.", "I recommend filing an STR.", "An STR has been submitted.",
    "File an STR with FINTRAC.", "Filing is required.",
])
def test_invalid_output_does_not_pass_even_without_numbers(text):
    assert not check(text).ok


def test_complete_draft_requires_real_sections_without_decision_language():
    body = ("**WHO**\nCardholder\n**WHAT**: Purchase\nWHEN: June 30, 2020\n"
            "WHERE: Merchant\nWHY: Review the RGS threshold.\nHOW: Model alert")

    def review(text):
        return check_narrative(text, TXN, *SCORES, require_sections=True)

    assert review(body).ok
    for invalid in (
        "WHO WHAT WHEN WHERE WHY HOW", body.replace("Purchase", ""),
        body.replace("WHERE:", ""), body + "\n**RGS** is met.", body + "\nI cannot help.",
    ):
        assert not review(invalid).ok
        assert review(invalid).draft_issues
