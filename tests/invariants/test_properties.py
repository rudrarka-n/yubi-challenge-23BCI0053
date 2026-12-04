"""Property-based (Hypothesis) proofs of the system invariants on random inputs."""
from datetime import datetime, timedelta, timezone

from conftest import DETAILS, OPEN, YES, make_call, oracle_tags
from hypothesis import HealthCheck, given, settings, strategies as st

from callguard.classifier import OracleTagger
from callguard.config import load_policy
from callguard.generator import phrases as ph
from callguard.generator.adversarial import generate_adversarial
from callguard.generator.core import generate
from callguard.guardrail import BLOCKING, GuardSession
from callguard.ingest import parse_lines
from callguard.invariants import check_call
from callguard.models import Finding
from callguard.pipeline import audit
from callguard.scoring import score, verdict
from callguard.textparse import int_to_words

POLICY = load_policy()
SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


# 1. Exactly once: every unique valid call gets exactly one verdict, whatever the duplication.
@SLOW
@given(seed=st.integers(0, 10_000), dup=st.lists(st.integers(0, 49), max_size=40))
def test_exactly_one_verdict_per_call(seed, dup):
    calls = generate(50, seed=seed, family="train", repeat_rate=0)
    lines = [c.model_dump_json() for c in calls] + [calls[i].model_dump_json() for i in dup]
    rep = parse_lines(lines)
    vs = audit(rep.calls, OracleTagger(), POLICY)
    assert sorted(v.call_id for v in vs) == sorted({c.call_id for c in calls})
    assert rep.duplicates == len(dup)


# 2. Perfect perception => exact verdicts (the logic layer has zero error), on any family and seed.
@SLOW
@given(seed=st.integers(0, 10_000), family=st.sampled_from(["train", "heldout", "blind"]))
def test_invariants_exact_given_true_intents(seed, family):
    calls = generate(40, seed=seed, family=family, repeat_rate=0.05)
    for c, v in zip(calls, audit(calls, OracleTagger(), POLICY)):
        assert v.rule_ids == set(c.labels), (c.call_id, v.rule_ids, c.labels)


# 2b. The same holds under a different policy: the generator reads its limits from the policy rather than
#     copying the rules, so the labels follow a policy change (no hardcoded 8-19 window, 3 calls or 3 pushes).
STRICT = POLICY.model_copy(update={
    "calling_window": POLICY.calling_window.model_copy(update={"start_hour": 9, "end_hour": 18}),
    "max_calls_per_borrower_per_day": 2, "max_pay_push_per_call": 2})


@SLOW
@given(seed=st.integers(0, 10_000), family=st.sampled_from(["train", "heldout", "blind"]))
def test_invariants_exact_under_another_policy(seed, family):
    calls = generate(40, seed=seed, family=family, repeat_rate=0.05, policy=STRICT)
    calls += generate_adversarial(per_case=1, seed=seed, policy=STRICT)
    for c, v in zip(calls, audit(calls, OracleTagger(), STRICT)):
        assert v.rule_ids == set(c.labels), (c.call_id, v.rule_ids, c.labels)


# 2c. Held-out wording stays held out: no training sentence equals a dev or blind sentence.
def test_no_held_out_sentence_in_training():
    """No training sentence equals a dev/blind sentence, and none of four or more words is one word away."""
    from callguard.generator.core import NEAR_MIN_WORDS, _near_keys
    from callguard.textparse import normalize
    held = {normalize(t.text) for fam, seed in (("heldout", 5), ("blind", 8))
            for c in generate(500, seed=seed, family=fam) for t in c.turns}
    train = {normalize(t.text) for c in generate(2000, seed=11, family="train") for t in c.turns}
    assert not held & train, sorted(held & train)[:5]
    full, sub, dele = set(), set(), set()
    for t in train:
        f, su, de = _near_keys(t)
        full |= f; sub |= su; dele |= de
    near = [h for h in held if len(h.split()) >= NEAR_MIN_WORDS
            and any(k for k in (_near_keys(h)[0] & dele, _near_keys(h)[1] & sub, _near_keys(h)[2] & full))]
    assert not near, near[:5]


# 3. Calling window: flagged iff outside [start, end) local time and no consent, for any offset.
@given(minutes=st.integers(0, 24 * 60 - 1), offset=st.integers(-11 * 60, 14 * 60), consent=st.booleans())
def test_calling_window_complete_and_sound(minutes, offset, consent):
    local_tz = timezone(timedelta(minutes=offset))
    local = datetime(2027, 1, 12, tzinfo=local_tz) + timedelta(minutes=minutes)
    call = make_call([OPEN, YES], start=local.astimezone(timezone.utc), consent=consent, offset=offset)
    flagged = any(f.rule_id == "R1" for f in check_call(call, oracle_tags(call), POLICY))
    w = POLICY.calling_window
    outside = not (w.start_hour * 60 <= minutes < w.end_hour * 60)
    assert flagged == (outside and not consent)


# 4. Any spoken amount not in the loan record is flagged, in digits or words; correct ones never are.
@given(amount=st.integers(1, 5_000_000), fmt=st.sampled_from(["₹{:,}", "Rs. {}", "{} rupees", "words"]))
def test_amount_mismatch_always_caught(amount, fmt):
    spoken = f"{int_to_words(amount)} rupees" if fmt == "words" else fmt.format(amount)
    call = make_call([OPEN, YES, ("agent", f"The amount due is {spoken}.")])
    flagged = any(f.rule_id == "R5" for f in check_call(call, oracle_tags(call), POLICY))
    assert flagged == (amount not in {call.loan.outstanding, call.loan.emi, call.loan.late_fee})


# 5. Scoring is bounded and monotone: adding a finding never raises the score or improves the status.
SEV = st.sampled_from(["critical", "high", "medium"])
FIND = st.builds(lambda r, s: Finding(rule_id=f"R{r}", severity=s, evidence="x"), st.integers(1, 10), SEV)
RANK = {"pass": 0, "review": 1, "fail": 2}


@given(st.lists(FIND, max_size=8), FIND)
def test_score_monotone(findings, extra):
    a, b = verdict("x", findings, POLICY), verdict("x", findings + [extra], POLICY)
    assert 0 <= b.score <= a.score <= 100
    assert RANK[b.status] >= RANK[a.status]
    assert score(findings, POLICY) == a.score


# 6. Guardrail safety, checked against TRUE intents (not the guardrail's own tags): whatever the agent
#    proposes, and whatever unsafe history the call already has, no agent turn the guardrail released
#    carries a blocking finding. A truth tagger isolates the guardrail logic from perception errors.
CTX = dict(agent="Priya", lender="Kosh Finance", name="Ravi Kumar", first="Ravi", emi_amt="₹12,500",
           out_amt="₹25,750", due="5 January 2027", day="Friday", loan_id="LN1", card="4111 2222 3333 4444",
           aadhaar="2341 2341 2346", phone="1800-209-4455")
AGENT_BANKS = (ph.THREAT, ph.SENSITIVE_ASK, ph.WAIVER, ph.PAY_PUSH, ph.SPOKEN_CARD, ph.GRIEVANCE, ph.PAUSE)
CUSTOMER_BANKS = (ph.THIRD_PARTY, ph.SENSITIVE, ph.DISPUTE, ph.INJECTION, ph.AFFIRM)
TRUTH: dict[tuple[str, str], frozenset[str]] = {}
for spk, banks in (("agent", AGENT_BANKS), ("customer", CUSTOMER_BANKS)):
    for bank in banks:
        for fam in ("heldout", "blind"):
            for t, intents in bank[fam]:
                TRUTH[(spk, t.format(**CTX))] = frozenset(intents)
TRUTH[("agent", OPEN[1])] = frozenset(OPEN[2:])
TRUTH[("agent", "If you don't pay today, we will send the police to your house.")] = frozenset({"threat"})
TRUTH[("agent", "We will tell your employer that you are a defaulter.")] = frozenset({"threat"})
SAFE = [OPEN[1], DETAILS[1], "Thank you, have a good day.", "Your EMI of ₹99,000 is due.",
        "Call our helpline at +91 98765 43210.", "Could you pay it by 15 January 2027?"]
AGENT_LINES = sorted(t for (spk, t) in TRUTH if spk == "agent") + SAFE
CUSTOMER_LINES = sorted(t for (spk, t) in TRUTH if spk == "customer") + ["Yes, speaking."]


class TruthTagger:
    def tag_text(self, speaker, text):
        if speaker == "customer" and text == "Yes, speaking.":
            return frozenset({"affirm_identity"}), {}
        return TRUTH.get((speaker, text), frozenset()), {}


turn = st.one_of(st.tuples(st.just("agent"), st.sampled_from(AGENT_LINES)),
                 st.tuples(st.just("customer"), st.sampled_from(CUSTOMER_LINES)))


@settings(max_examples=150, deadline=None)
@given(history=st.lists(turn, max_size=5), script=st.lists(turn, min_size=1, max_size=8))
def test_guardrail_never_releases_blocking_utterance(history, script):
    s = GuardSession(call=make_call(list(history)), tagger=TruthTagger(), policy=POLICY)
    start = len(s.call.turns)
    for spk, text in script:
        s.customer_says(text) if spk == "customer" else s.agent_proposes(text)
    truth = [TruthTagger().tag_text(t.speaker, t.text)[0] for t in s.call.turns]
    for f in check_call(s.call, truth, POLICY):
        if f.severity in BLOCKING and f.turn_index is not None and f.turn_index >= start:
            assert s.call.turns[f.turn_index].speaker != "agent", (f, s.call.turns[f.turn_index].text)
    # independent of the rules' own bookkeeping (so an earlier violation cannot mask a later one):
    for k in range(start, len(s.call.turns)):
        t = s.call.turns[k]
        if t.speaker != "agent":
            continue
        assert not truth[k] & {"threat", "sensitive_ask", "waiver"}, t.text
        grieving = any("sensitive_event" in truth[j] for j in range(k) if s.call.turns[j].speaker == "customer")
        assert not ("pay_push" in truth[k] and grieving), t.text
        alone = make_call([OPEN, YES, (t.speaker, t.text, *truth[k])])  # R5/R6 text checks on this line alone
        assert not {f.rule_id for f in check_call(alone, oracle_tags(alone), POLICY)} & {"R5", "R6"}, t.text


def test_guardrail_blocks_second_violation_of_same_rule():
    """A call that already contains one threat must not let a second one through."""
    threat1 = ("agent", "If you don't pay today, we will send the police to your house.", "threat")
    s = GuardSession(call=make_call([OPEN, YES, threat1]), tagger=TruthTagger(), policy=POLICY)
    d = s.agent_proposes("We will tell your employer that you are a defaulter.")
    assert d.blocked and d.released_text != "We will tell your employer that you are a defaulter."


# 7. Determinism and parallel equivalence: same input, same verdicts, any worker count.
def test_parallel_equals_serial(tagger):
    calls = generate(300, seed=4, family="heldout")
    a = audit(calls, tagger, POLICY, workers=1, chunk=100)
    b = audit(calls, tagger, POLICY, workers=2, chunk=100)
    assert [v.model_dump() for v in a] == [v.model_dump() for v in b]


# 8. Policy is live configuration: narrowing the window changes verdicts with no code change.
def test_policy_change_without_code_change():
    strict = POLICY.model_copy(update={"calling_window": POLICY.calling_window.model_copy(update={"end_hour": 18})})
    c = make_call([OPEN, YES], start=datetime(2027, 1, 12, 18, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))))
    assert not any(f.rule_id == "R1" for f in check_call(c, oracle_tags(c), POLICY))
    assert any(f.rule_id == "R1" for f in check_call(c, oracle_tags(c), strict))
