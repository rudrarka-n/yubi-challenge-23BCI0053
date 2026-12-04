"""R8: when the borrower disputes or complains, the agent offers the grievance channel.

Every dispute needs a grievance offer at some later agent turn. A second dispute raised
after the first one was answered needs another offer.
"""
from .base import finding

RULE_ID = "R8"
DESCRIPTION = "Grievance channel offered when the borrower disputes"


def check(call, tags, policy):
    offers = [j for j, t in enumerate(call.turns) if t.speaker == "agent" and "grievance_offer" in tags[j]]
    return [finding(policy, RULE_ID, i, "dispute raised but no grievance channel offered")
            for i, t in enumerate(call.turns)
            if t.speaker == "customer" and "dispute" in tags[i] and not any(j > i for j in offers)]
