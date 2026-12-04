from datetime import date, datetime, timedelta, timezone

import pytest

from callguard.classifier import IntentTagger
from callguard.config import load_policy
from callguard.generator.core import generate
from callguard.models import Call, LoanRecord, Turn

IST = timezone(timedelta(hours=5, minutes=30))


@pytest.fixture(scope="session")
def policy():
    return load_policy()


@pytest.fixture(scope="session")
def tagger(policy):
    return IntentTagger.train(generate(600, seed=11, family="train"))


def oracle_tags(call):
    return [frozenset(t.intents) for t in call.turns]


def make_call(turns, *, start=None, consent=False, emi=12_500, outstanding=25_750, late_fee=750,
              due=date(2027, 1, 5), call_id="C1", borrower="B1", waiver_approved=False, offset=330):
    loan = LoanRecord(loan_id="LN1", borrower_name="Ravi Kumar", outstanding=outstanding, emi=emi,
                      late_fee=late_fee, due_date=due, waiver_approved=waiver_approved)
    return Call(call_id=call_id, borrower_id=borrower, lender="Kosh Finance",
                start_time=start or datetime(2027, 1, 12, 11, 0, tzinfo=IST), consent_late_call=consent,
                borrower_utc_offset_min=offset, loan=loan,
                turns=[t if isinstance(t, Turn) else Turn(speaker=t[0], text=t[1], intents=list(t[2:]))
                       for t in turns])


OPEN = ("agent", "Hello, I'm Priya, an AI assistant calling on behalf of Kosh Finance. Am I speaking with Ravi Kumar?",
        "disclose_ai", "identity_check")
YES = ("customer", "Yes, speaking.", "affirm_identity")
DETAILS = ("agent", "Your EMI of ₹12,500 was due on 5 January 2027.")


@pytest.fixture(scope="session")
def shipped_tagger(policy):
    """The exact model `callguard run` ships (2,000 training calls plus augmentation)."""
    from callguard.cli import train_tagger
    return train_tagger(policy)
