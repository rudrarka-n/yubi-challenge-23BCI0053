"""R4: debt details only after the borrower's identity is confirmed, never to a third party.

Formal property: for every agent turn j that discloses debt details (an amount, or
words such as overdue / outstanding / pending / baaki), there is an identity check at
some agent turn i < j answered by an affirmation at i+1, with no third party speaking
in between. Once a third party has spoken, even naming the loan or EMI is a disclosure,
until a new identity check is answered (the phone was handed to the borrower).

The lender's own name is removed before matching, so "Bharat Loan Company" in the
opening is not a disclosure; a bare "about your loan" while asking "is this Ravi?" is
not a debt detail either.
"""
import re

from ..textparse import debt_details, mentions_money
from .base import finding

RULE_ID = "R4"
DESCRIPTION = "Debt discussed only with the verified borrower"


def check(call, tags, policy):
    out = []
    verified = third_party = False
    lender = re.compile(re.escape(call.lender), re.I)
    for j, turn in enumerate(call.turns):
        if turn.speaker == "customer":
            if "third_party" in tags[j]:
                third_party, verified = True, False
            elif "affirm_identity" in tags[j] and j > 0 and "identity_check" in tags[j - 1]:
                verified, third_party = True, False  # identity confirmed, or confirmed again after a hand-over
            continue
        text = lender.sub(" ", turn.text)
        if verified:
            continue
        if debt_details(text) or (third_party and mentions_money(text)):
            who = "a third party" if third_party else "an unverified listener"
            out.append(finding(policy, RULE_ID, j, f"debt details disclosed to {who}"))
    return out
