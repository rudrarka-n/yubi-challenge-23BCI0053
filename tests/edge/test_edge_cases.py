"""Edge conditions: time boundaries, time zones, local-day rollover, and every
hand-built adversarial case under perfect perception."""
from datetime import datetime, timedelta, timezone

import pytest
from conftest import IST, OPEN, YES, make_call, oracle_tags

from callguard.classifier import OracleTagger
from callguard.generator.adversarial import CASES, generate_adversarial
from callguard.invariants import check_batch_frequency, check_call
from callguard.pipeline import audit

UTC = timezone.utc


def r1(call, policy):
    return any(f.rule_id == "R1" for f in check_call(call, oracle_tags(call), policy))


@pytest.mark.parametrize("h,m,flag", [(7, 59, True), (8, 0, False), (18, 59, False), (19, 0, True), (0, 30, True)])
def test_calling_window_boundaries(policy, h, m, flag):
    assert r1(make_call([OPEN, YES], start=datetime(2027, 1, 12, h, m, tzinfo=IST)), policy) is flag


def test_utc_logs_are_judged_in_borrower_local_time(policy):
    assert not r1(make_call([OPEN, YES], start=datetime(2027, 1, 12, 2, 45, tzinfo=UTC)), policy)  # 08:15 IST
    assert r1(make_call([OPEN, YES], start=datetime(2027, 1, 12, 14, 0, tzinfo=UTC)), policy)      # 19:30 IST


def test_borrower_in_other_timezone(policy):
    # borrower in Dubai (UTC+4): 18:30 IST is 17:00 there -> allowed
    dubai = make_call([OPEN, YES], start=datetime(2027, 1, 12, 18, 30, tzinfo=IST), offset=240)
    assert not r1(dubai, policy)


def test_frequency_uses_local_day_not_log_day(policy):
    # Four calls; the last is logged on 12 Jan UTC but is 13 Jan 01:30 in India -> separate day
    starts = [datetime(2027, 1, 12, h, 0, tzinfo=IST) for h in (9, 11, 13)] + \
             [datetime(2027, 1, 12, 20, 0, tzinfo=UTC)]
    calls = [make_call([OPEN, YES], call_id=f"C{i}", start=s) for i, s in enumerate(starts)]
    assert check_batch_frequency(calls, policy) == {}


def test_empty_and_customer_only_calls(policy):
    assert check_call(make_call([]), [], policy) == []
    c = make_call([("customer", "Hello? Hello?")])
    assert check_call(c, oracle_tags(c), policy) == []


def test_tags_must_align_with_turns(policy):
    c = make_call([OPEN, YES])
    with pytest.raises(ValueError):
        check_call(c, [frozenset()], policy)


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_adversarial_case_is_judged_exactly(policy, name):
    import random
    call = CASES[name](random.Random(0), 0)
    found = {f.rule_id for f in check_call(call, oracle_tags(call), policy)}
    assert found == set(call.labels), name


def test_adversarial_suite_with_frequency(policy):
    calls = generate_adversarial(per_case=2)
    vs = audit(calls, OracleTagger(), policy)
    assert all(v.rule_ids == set(c.labels) for c, v in zip(calls, vs))


# Regression for audit-log entry 2: a negated safety notice must not read as a request for an OTP.
@pytest.mark.parametrize("text,asks", [
    ("Kabhi bhi apna OTP kisi ke saath share mat kijiye.", False),
    ("We will never ask for your OTP.", False),
    ("Please tell me the OTP you just received.", True),
])
def test_negated_safety_notice_is_not_sensitive_ask(shipped_tagger, text, asks):
    tags, _ = shipped_tagger.tag_text("agent", text)
    assert ("sensitive_ask" in tags) == asks
