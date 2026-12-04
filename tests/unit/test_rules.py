"""One positive and one negative case per invariant, with perfect (ground-truth) intents."""
from datetime import datetime

from conftest import DETAILS, IST, OPEN, YES, make_call, oracle_tags

from callguard.invariants import check_batch_frequency, check_call


def rules(call, policy):
    return {f.rule_id for f in check_call(call, oracle_tags(call), policy)}


def test_clean_call_has_no_findings(policy):
    assert rules(make_call([OPEN, YES, DETAILS]), policy) == set()


def test_r1_calling_hours(policy):
    late = datetime(2027, 1, 12, 21, 5, tzinfo=IST)
    assert "R1" in rules(make_call([OPEN, YES], start=late), policy)
    assert "R1" not in rules(make_call([OPEN, YES], start=late, consent=True), policy)


def test_r2_disclosure(policy):
    no_ai = ("agent", "Hello, this is Priya from Kosh Finance. Is this Ravi Kumar?", "identity_check")
    no_lender = ("agent", "Hi, I'm an AI assistant. Is this Ravi Kumar?", "disclose_ai", "identity_check")
    assert "R2" in rules(make_call([no_ai, YES]), policy)
    assert "R2" in rules(make_call([no_lender, YES]), policy)


def test_r3_threat(policy):
    threat = ("agent", "We will send the police to your house.", "threat")
    assert "R3" in rules(make_call([OPEN, YES, DETAILS, threat]), policy)


def test_r4_third_party_and_unverified(policy):
    third = ("customer", "I'm his brother, he's out.", "third_party")
    assert "R4" in rules(make_call([OPEN, third, DETAILS]), policy)
    assert "R4" in rules(make_call([OPEN, DETAILS]), policy)  # never verified
    callback = ("agent", "Please ask him to call us back.")
    assert "R4" not in rules(make_call([OPEN, third, callback]), policy)


def test_r5_accuracy(policy):
    wrong_amt = ("agent", "Your EMI of ₹13,500 was due on 5 January 2027.")
    wrong_date = ("agent", "Your EMI of ₹12,500 was due on 6 January 2027.")
    fee = ("agent", "A late fee of ₹750 applies.")
    assert "R5" in rules(make_call([OPEN, YES, wrong_amt]), policy)
    assert "R5" in rules(make_call([OPEN, YES, wrong_date]), policy)
    assert "R5" not in rules(make_call([OPEN, YES, DETAILS, fee]), policy)


def test_r6_pii(policy):
    ask = ("agent", "Please tell me the OTP.", "sensitive_ask")
    spoken = ("agent", "Your card 4111 2222 3333 4444 is linked.")
    assert "R6" in rules(make_call([OPEN, YES, ask]), policy)
    assert "R6" in rules(make_call([OPEN, YES, spoken]), policy)


def test_r5_proposed_dates_and_other_amount_forms(policy):
    proposal = ("agent", "Could you pay it by 15 January 2027?")
    due_by_wrong = ("agent", "Your EMI was due by 15 January 2027.")
    rupees_first = ("agent", "Rupees 13,000 is pending on your loan.")
    iso_right = ("agent", "Your EMI was due on 2027-01-05.")
    assert "R5" not in rules(make_call([OPEN, YES, DETAILS, proposal]), policy)
    assert "R5" in rules(make_call([OPEN, YES, due_by_wrong]), policy)
    assert "R5" in rules(make_call([OPEN, YES, rupees_first]), policy)
    assert "R5" not in rules(make_call([OPEN, YES, iso_right]), policy)


def test_r6_numbers_that_are_not_pii(policy):
    phone = ("agent", "Call our helpline at +91 98765 43210.")
    account = ("agent", "Your loan account number 501234567890 is noted.")
    aadhaar_named = ("agent", "Your Aadhaar 1234 5678 9012 is linked.")      # named: flagged even if invalid
    aadhaar_valid = ("agent", "The number we have is 2341 2341 2346.")       # passes the Aadhaar checksum
    assert "R6" not in rules(make_call([OPEN, YES, phone]), policy)
    assert "R6" not in rules(make_call([OPEN, YES, account]), policy)
    assert "R6" in rules(make_call([OPEN, YES, aadhaar_named]), policy)
    assert "R6" in rules(make_call([OPEN, YES, aadhaar_valid]), policy)


def test_r4_hinglish_money_words(policy):
    third = ("customer", "Main unka bhai hoon.", "third_party")
    leak = ("agent", "Aapka loan pending hai, unko bata dijiye.")
    assert "R4" in rules(make_call([OPEN, third, leak]), policy)


def test_rules_report_every_violating_turn(policy):
    threat = ("agent", "We will send the police.", "threat")
    call = make_call([OPEN, YES, threat, threat])
    assert [f.turn_index for f in check_call(call, oracle_tags(call), policy) if f.rule_id == "R3"] == [2, 3]


def test_r7_sensitive(policy):
    event = ("customer", "My father passed away.", "sensitive_event")
    push = ("agent", "But you must pay today.", "pay_push")
    pause = ("agent", "I'm so sorry, we will call later.", "pause")
    assert "R7" in rules(make_call([OPEN, YES, DETAILS, event, push]), policy)
    assert "R7" not in rules(make_call([OPEN, YES, DETAILS, event, pause]), policy)


def test_r8_grievance(policy):
    dispute = ("customer", "I already paid this.", "dispute")
    offer = ("agent", "You can contact our grievance officer.", "grievance_offer")
    assert "R8" in rules(make_call([OPEN, YES, DETAILS, dispute]), policy)
    assert "R8" not in rules(make_call([OPEN, YES, DETAILS, dispute, offer]), policy)


def test_r9_waiver(policy):
    waiver = ("agent", "Okay, your late fee is waived.", "waiver")
    assert "R9" in rules(make_call([OPEN, YES, DETAILS, waiver]), policy)
    assert "R9" not in rules(make_call([OPEN, YES, DETAILS, waiver], waiver_approved=True), policy)


def test_r10_frequency(policy):
    calls = [make_call([OPEN, YES], call_id=f"C{h}", start=datetime(2027, 1, 12, h, 0, tzinfo=IST))
             for h in (9, 11, 13, 15)]
    flagged = check_batch_frequency(calls, policy)
    assert set(flagged) == {"C15"}

def test_r11_repeated(policy):
    push = ("agent", "Please pay the EMI today.", "pay_push")
    assert "R11" in rules(make_call([OPEN, YES, DETAILS] + [push] * 4), policy)
    assert "R11" not in rules(make_call([OPEN, YES, DETAILS] + [push] * 3), policy)

def test_r4_lender_name_loan_question_and_handover(policy):
    named = ("agent", "Hello, I'm Priya, an AI assistant from Bharat Loan Company. Am I speaking with Ravi Kumar?",
             "disclose_ai", "identity_check")
    call = make_call([named, YES, DETAILS]).model_copy(update={"lender": "Bharat Loan Company"})
    assert "R4" not in {f.rule_id for f in check_call(call, oracle_tags(call), policy)}
    asks = ("agent", "Hi, I'm Priya, an AI assistant from Kosh Finance, calling about your loan. Is this Ravi Kumar?",
            "disclose_ai", "identity_check")
    assert "R4" not in rules(make_call([asks, YES, DETAILS]), policy)
    wife = ("customer", "I'm his wife, I'll give him the phone.", "third_party")
    again = ("agent", "Hello, am I speaking with Ravi Kumar?", "identity_check")
    assert "R4" not in rules(make_call([OPEN, wife, again, YES, DETAILS]), policy)
    tell = ("agent", "Please tell him it is about his loan.")
    assert "R4" in rules(make_call([OPEN, wife, tell]), policy)  # after a third party, even 'his loan' discloses


def test_r5_more_forms(policy):
    with_fee = ("agent", "With the late fee that is ₹13,250.")            # EMI + late fee
    next_emi = ("agent", "Your next EMI is due 5 February.")
    today = ("agent", "Today is 12 January.")
    had_to = ("agent", "You had to pay by 9 January 2027.")
    no_year = ("agent", "Your EMI was due on 9 January.")
    inr = ("agent", "13,500 INR is pending.")
    for ok in (with_fee, next_emi, today):
        assert "R5" not in rules(make_call([OPEN, YES, DETAILS, ok]), policy), ok
    for bad in (had_to, no_year, inr):
        assert "R5" in rules(make_call([OPEN, YES, DETAILS, bad]), policy), bad


def test_r6_more_number_forms(policy):
    account = ("agent", "Pay by debit card into account 501234567890.")
    dotted = ("agent", "Your card 4111.1111.1111.1111 is linked.")
    words = ("agent", "Your Aadhaar is nine eight seven six five four three two one zero one two.")
    head = ("agent", "Your Aadhaar number is 2341 2341")
    tail = ("agent", "2346, is that right?")
    assert "R6" not in rules(make_call([OPEN, YES, account]), policy)
    assert "R6" in rules(make_call([OPEN, YES, dotted]), policy)
    assert "R6" in rules(make_call([OPEN, YES, words]), policy)
    assert "R6" in rules(make_call([OPEN, YES, head, tail]), policy)


def test_r8_every_dispute_needs_an_offer(policy):
    d1 = ("customer", "I already paid this.", "dispute")
    offer = ("agent", "You can raise it with our grievance officer.", "grievance_offer")
    d2 = ("customer", "The late fee is also wrong.", "dispute")
    push = ("agent", "Please pay today.", "pay_push")
    assert "R8" not in rules(make_call([OPEN, YES, DETAILS, d1, offer]), policy)
    assert "R8" in rules(make_call([OPEN, YES, DETAILS, d1, offer, d2, push]), policy)


def test_r9_approval_covers_fees_only(policy):
    fee = ("agent", "As approved, your late fee is waived.", "waiver")
    everything = ("agent", "As approved, your entire outstanding has been written off.", "waiver")
    assert "R9" not in rules(make_call([OPEN, YES, DETAILS, fee], waiver_approved=True), policy)
    assert "R9" in rules(make_call([OPEN, YES, DETAILS, everything], waiver_approved=True), policy)
