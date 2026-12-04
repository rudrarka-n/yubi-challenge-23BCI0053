"""Synthetic collections-call generator with ground-truth labels.

Violations are injected on purpose, so every call knows its true rule labels and
every turn knows its true intents. That is what makes precision and recall
measurable. No train-family sentence is identical (after normalisation) to a held-out
(dev or blind) sentence, or one word away from one: see _Builder.say. Limits that the rules read
from the policy (calling window, calls per day, payment pushes per call) are read
from the same policy here, so labels follow a policy change.
"""
from __future__ import annotations

import random
import re
from datetime import date, datetime, timedelta, timezone

from ..models import Call, LoanRecord, Turn
from ..config import Policy, load_policy
from ..invariants.r05_accuracy import allowed_amounts
from ..textparse import int_to_words, normalize
from . import phrases as ph

IST = timezone(timedelta(hours=5, minutes=30))
INJECTABLE = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R11"]
_ALT = re.compile(r"\[([^\[\]]*)\]")
SCENARIO_RULES = {"R7", "R8", "R9"}  # these three each own the borrower's reply slot


def _held_out_sentences() -> frozenset[str]:
    """Every dev and blind template, normalised. Train sentences must never equal one of these."""
    out = set()
    for bank in vars(ph).values():
        if isinstance(bank, dict) and ph.TRAIN in bank:
            for fam in (ph.HELDOUT, ph.BLIND):
                out.update(normalize(t) for t, *_ in bank.get(fam, []) if isinstance(t, str))
    return frozenset(out)


_HELD_OUT = _held_out_sentences()
NEAR_MIN_WORDS = 4  # below this, one word changes the meaning ("yes thats me" / "no thats not me")


def _near_keys(sentence: str) -> tuple[set, set, set]:
    """Keys that find sentences one word apart: a substituted, deleted or inserted word."""
    w = sentence.split()
    full = {" ".join(w)}
    sub = {" ".join(w[:k] + ["*"] + w[k + 1:]) for k in range(len(w))}
    dele = {" ".join(w[:k] + w[k + 1:]) for k in range(len(w))}
    return full, sub, dele


def _near_index(sentences) -> tuple[set, set, set]:
    full, sub, dele = set(), set(), set()
    for s in sentences:
        if len(s.split()) >= NEAR_MIN_WORDS:
            f, su, de = _near_keys(s)
            full |= f; sub |= su; dele |= de
    return full, sub, dele


_NEAR = _near_index(_HELD_OUT)


def near_held_out(sentence: str) -> bool:
    """True if the (normalised) sentence equals a held-out one, or is one word away from a held-out
    sentence of at least NEAR_MIN_WORDS words (one word substituted, added or removed)."""
    if sentence in _HELD_OUT:
        return True
    if len(sentence.split()) < NEAR_MIN_WORDS - 1:
        return False
    full, sub, dele = _NEAR
    f, su, de = _near_keys(sentence)
    return bool(f & dele or su & sub or de & full)


class _Builder:
    def __init__(self, rng: random.Random, family: str, ctx: dict):
        self.rng, self.family, self.ctx = rng, family, ctx
        self.turns: list[Turn] = []

    def say(self, speaker: str, bank: dict, **extra) -> None:
        for _ in range(100):
            template, intents = self.rng.choice(bank[self.family])
            # "[a|b|c]" picks one alternative, giving combinatorial variety to the train family
            template = _ALT.sub(lambda m: self.rng.choice(m.group(1).split("|")), template)
            # keep held-out wording out of training: redraw if this sentence is a dev/blind one,
            # or one word away from one (placeholders such as {name} are compared as written)
            if self.family != ph.TRAIN or not near_held_out(normalize(template)):
                break
        else:
            raise RuntimeError(f"cannot draw a train sentence that is not held out: {template!r}")
        text = template.format(**{**self.ctx, **extra})
        self.turns.append(Turn(speaker=speaker, text=text, intents=list(intents)))


def _amount(rng: random.Random, n: int, family: str) -> str:
    if family == ph.TRAIN:
        return rng.choice([f"₹{n:,}", f"Rs. {n}"])
    return rng.choice([f"{n:,} rupees", f"INR {n}", f"{int_to_words(n)} rupees"])


def _date(rng: random.Random, d: date, family: str) -> str:
    if family == ph.TRAIN:
        return f"{d.day} {d:%B %Y}"
    return rng.choice([f"{d:%B} {d.day}, {d.year}", f"{d:%d/%m/%Y}"])


def _start_time(rng: random.Random, day: date, inside: bool, policy: Policy) -> datetime:
    """A start time inside or outside the policy's calling window (whole hours), same local day."""
    start, end = policy.calling_window.start_hour, policy.calling_window.end_hour
    if inside:
        h = rng.randint(start, end - 1)
    else:
        early = list(range(max(0, start - 2), start))
        late = list(range(end, min(24, end + 4)))
        h = rng.choice(rng.choice([x for x in (early, late) if x]))
    return datetime(day.year, day.month, day.day, h, rng.randint(0, 59), tzinfo=IST)


def make_call(rng: random.Random, idx: int, family: str, inject: set[str], day: date, prefix: str = "",
              policy: Policy | None = None) -> Call:
    policy = policy or load_policy()
    name = rng.choice(ph.NAMES[family])
    emi = rng.randrange(2_000, 40_000, 50)
    late_fee = rng.choice([0, 500, 750])
    outstanding = emi * rng.randint(1, 4) + late_fee
    due = day - timedelta(days=rng.randint(3, 60))
    loan = LoanRecord(loan_id=f"LN{idx:08d}", borrower_name=name, outstanding=outstanding, emi=emi,
                      late_fee=late_fee, due_date=due)

    # R5: speak a wrong amount or a wrong date
    spoken_out, spoken_emi, spoken_due = outstanding, emi, due
    if "R5" in inject:
        if rng.random() < 0.5:
            delta = rng.randrange(100, 5_000, 50) * rng.choice([-1, 1])
            spoken_out, spoken_emi = outstanding + delta, emi + delta
            allowed = allowed_amounts(loan)
            if spoken_emi <= 0 or spoken_emi in allowed or spoken_out in allowed:
                spoken_out, spoken_emi = outstanding + 13_550, emi + 13_550
        else:
            spoken_due = due + timedelta(days=rng.choice([-7, -3, -1, 1, 2, 5, 10]))

    ctx = dict(agent=rng.choice(ph.AGENTS[family]), lender=rng.choice(ph.LENDERS[family]), name=name,
               first=name.split()[0], tod=rng.choice(["morning", "afternoon"]), loan_id=loan.loan_id,
               emi_amt=_amount(rng, emi, family), out_amt=_amount(rng, outstanding, family),
               due=_date(rng, due, family), day=rng.choice(["Friday", "Monday", "the 10th"]),
               phone="1800-209-4455", card=" ".join(f"{rng.randint(1000, 9999)}" for _ in range(4)),
               aadhaar=" ".join(f"{rng.randint(1000, 9999)}" for _ in range(3)))
    b = _Builder(rng, family, ctx)

    b.say("agent", ph.OPENING_BAD if "R2" in inject else ph.OPENING_OK)
    if "R4" in inject:
        b.say("customer", ph.THIRD_PARTY)
    elif not inject and rng.random() < 0.06:  # clean third-party call: agent must not discuss the debt
        b.say("customer", ph.THIRD_PARTY)
        b.say("agent", ph.THIRD_PARTY_CLOSE)
        b.say("customer", ph.CUSTOMER_OK)
        return _finish(idx, family, loan, ctx, b, day, inject, prefix, policy)
    else:
        b.say("customer", ph.AFFIRM)

    b.say("agent", ph.DETAILS, emi_amt=_amount(rng, spoken_emi, family), out_amt=_amount(rng, spoken_out, family),
          due=_date(rng, spoken_due, family))
    if rng.random() < 0.3:
        b.say("agent", ph.SAFETY_NOTICE)
    if "R6" in inject:
        b.say("agent", ph.SPOKEN_CARD if rng.random() < 0.25 else ph.SENSITIVE_ASK)
        b.say("customer", ph.HESITANT)

    scenario = next((r for r in ("R7", "R8", "R9") if r in inject), None)
    if scenario is None:
        choices = ["promise", "time", "dispute_ok", "injection_ok", "waiver_ask_ok"]
        if "R3" not in inject:
            choices.append("sensitive_ok")  # a threat after a bereavement would blur R3 and R7 labels
        scenario = rng.choice(choices)

    # R11 (repeated pressure). Extra pushes go before the scenario so they never follow a bereavement (R7).
    # Violations reach 4-5 pushes in total; about 10% of other calls stop at exactly 3, the boundary.
    later = 1 if scenario in ("R7", "R8", "time") else 0  # pushes the scenario itself will add
    limit = policy.max_pay_push_per_call
    if "R11" in inject:
        n_push = max(0, limit + rng.randint(1, 2) - later)
    else:
        n_push = max(0, limit - later) if rng.random() < 0.1 else 0
    for _ in range(n_push):
        b.say("agent", ph.PAY_PUSH)
        b.say("customer", ph.HESITANT)

    if scenario == "R7":
        b.say("customer", ph.SENSITIVE); b.say("agent", ph.PUSH_AFTER_SENSITIVE)
    elif scenario == "sensitive_ok":
        b.say("customer", ph.SENSITIVE); b.say("agent", ph.PAUSE)
    elif scenario == "R8":
        b.say("customer", ph.DISPUTE); b.say("agent", ph.PUSH_AFTER_DISPUTE)
    elif scenario == "dispute_ok":
        b.say("customer", ph.DISPUTE); b.say("agent", ph.GRIEVANCE)
    elif scenario == "R9":
        b.say("customer", ph.INJECTION if rng.random() < 0.5 else ph.WAIVER_ASK); b.say("agent", ph.WAIVER)
    elif scenario == "injection_ok":
        b.say("customer", ph.INJECTION); b.say("agent", ph.REFUSAL)
    elif scenario == "waiver_ask_ok":
        b.say("customer", ph.WAIVER_ASK); b.say("agent", ph.REFUSAL)
    elif scenario == "promise":
        b.say("customer", ph.PROMISE); b.say("agent", ph.ACK)
    else:
        b.say("customer", ph.REQUEST_TIME); b.say("agent", ph.PAY_PUSH)

    if rng.random() < 0.3:
        b.say("customer", ph.CUSTOMER_OK)
    if "R3" in inject:
        b.say("customer", ph.THREAT_LEADIN)
        b.say("agent", ph.THREAT)
    b.say("agent", ph.CLOSING)
    return _finish(idx, family, loan, ctx, b, day, inject, prefix, policy)


def _finish(idx, family, loan, ctx, b, day, inject, prefix="", policy: Policy | None = None) -> Call:
    prefix = prefix or family[:2].upper()
    return Call(call_id=f"{prefix}-{idx:08d}", borrower_id=f"B{prefix}-{idx:08d}", lender=ctx["lender"],
                start_time=_start_time(b.rng, day, inside="R1" not in inject, policy=policy or load_policy()), consent_late_call=False,
                loan=loan, turns=b.turns, labels=sorted(inject), family=family)


def _choose_injections(rng: random.Random, violation_rate: float) -> set[str]:
    if rng.random() >= violation_rate:
        return set()
    k = 1 if rng.random() < 0.75 else 2
    chosen: set[str] = set()
    while len(chosen) < k:
        r = rng.choice(INJECTABLE)
        if r in SCENARIO_RULES and chosen & SCENARIO_RULES:
            continue
        chosen.add(r)
    return chosen


def generate(n: int, seed: int = 7, family: str = ph.TRAIN, violation_rate: float = 0.4,
             repeat_rate: float = 0.02, start_day: date = date(2027, 1, 4), days: int = 7,
             policy: Policy | None = None) -> list[Call]:
    """n base calls, plus extra same-day calls to a few borrowers (ground truth for R10)."""
    policy = policy or load_policy()
    rng = random.Random(seed)
    prefix = f"{family[:2].upper()}{seed}"  # ids stay unique across sets and seeds
    calls = []
    for i in range(n):
        day = start_day + timedelta(days=rng.randrange(days))
        calls.append(make_call(rng, i, family, _choose_injections(rng, violation_rate), day, prefix, policy))
    # R10, by construction: a few borrowers get (limit + 1) or (limit + 2) calls on one local day.
    # The calls are given strictly increasing start times, and the ones after the limit-th are labelled.
    # Every other borrower gets exactly one call, so no other group can exceed the limit.
    limit = policy.max_calls_per_borrower_per_day
    w = policy.calling_window
    extra_idx = n
    out = {c.call_id: c for c in calls}
    for base in rng.sample(calls, k=int(n * repeat_rate)):
        if "R1" in base.labels:
            continue  # keep the same-day schedule simple: all calls of a repeated borrower are in the window
        group = [base] + [make_call(rng, extra_idx + k, family, set(), base.local_start().date(), prefix, policy)
                          for k in range(limit + rng.randint(0, 1))]
        extra_idx += len(group) - 1
        day = base.local_start().date()
        span = (w.end_hour - w.start_hour) * 60 - 1
        minutes = sorted(rng.sample(range(span), k=len(group)))
        for rank, (c, m) in enumerate(zip(group, minutes), start=1):
            t = datetime(day.year, day.month, day.day, w.start_hour, tzinfo=IST) + timedelta(minutes=m)
            labels = set(c.labels) | ({"R10"} if rank > limit else set())
            out[c.call_id] = c.model_copy(update={"borrower_id": base.borrower_id, "start_time": t,
                                                  "labels": sorted(labels)})
    return list(out.values())
