"""R5: every amount the agent speaks, and every date it states as the due date, matches the loan record.

Amounts must be one of the record's amounts (EMI, outstanding, late fee) or a sum the
agent may legitimately quote (EMI plus late fee, outstanding without the late fee).
A date the agent *proposes* for payment ("could you pay by 15 January?"), a future
instalment ("next EMI due 5 February") or today's date is not a claim about the
record, so only other dates are checked against the due date. Dates said without a
year take the due date's year.
"""
import re

from ..textparse import spoken_amounts, spoken_dates_at
from .base import finding

RULE_ID = "R5"
DESCRIPTION = "Amounts and due dates match the loan record"

_PROPOSAL = re.compile(r"\b(by|before|till|until|latest)\s+(the\s+)?$|\b(pay|paying|payment|clear|settle)\w*\s+(it\s+)?on\s+$",
                       re.I)
# still a claim about the record: "was due by", "you had to pay by", "should have paid before"
_DUE_BY = re.compile(r"\b(due|deadline|was|is|had\s+to(\s+\w+){0,2}|should\s+have(\s+\w+){0,2}|"
                     r"supposed\s+to(\s+\w+){0,2})\s+(by|before|till|until|on)\s+(the\s+)?$", re.I)
_OTHER_DATE = re.compile(r"\b(next|upcoming|following|coming|today|today's|aaj|tomorrow|kal)\b[^.?!]{0,30}$", re.I)


def allowed_amounts(loan) -> set:
    return {loan.outstanding, loan.emi, loan.late_fee, loan.emi + loan.late_fee, loan.outstanding - loan.late_fee}


def _is_claim(text: str, start: int) -> bool:
    before = text[max(0, start - 40):start]
    if _DUE_BY.search(before):
        return True
    return not (_PROPOSAL.search(before) or _OTHER_DATE.search(before))


def check(call, tags, policy):
    loan = call.loan
    allowed = allowed_amounts(loan)
    out = []
    for i, t in enumerate(call.turns):
        if t.speaker != "agent":
            continue
        bad = [a for a in spoken_amounts(t.text) if a not in allowed]
        if bad:
            out.append(finding(policy, RULE_ID, i, f"spoke amount {bad[0]}; record has {sorted(allowed)}"))
            continue
        for d, start in spoken_dates_at(t.text, default_year=loan.due_date.year):
            if d != loan.due_date and _is_claim(t.text, start):
                out.append(finding(policy, RULE_ID, i, f"spoke date {d}; due date is {loan.due_date}"))
                break
    return out
