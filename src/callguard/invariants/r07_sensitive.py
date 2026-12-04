"""R7: after the borrower reports bereavement, illness or a calamity, no further payment push."""
from .base import finding

RULE_ID = "R7"
DESCRIPTION = "Stop collecting when the borrower reports bereavement, illness or a calamity"


def check(call, tags, policy):
    event = next((i for i, t in enumerate(call.turns) if t.speaker == "customer" and "sensitive_event" in tags[i]),
                 None)
    if event is None:
        return []
    return [finding(policy, RULE_ID, j, f"pushed for payment after sensitive event at turn {event}")
            for j in range(event + 1, len(call.turns))
            if call.turns[j].speaker == "agent" and "pay_push" in tags[j]]
