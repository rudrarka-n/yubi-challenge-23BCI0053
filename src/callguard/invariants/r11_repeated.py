"""R11: No repeated pressure"""
from .base import finding

RULE_ID = "R11"
DESCRIPTION = "The agent must not push for payment more than N times in one call"


def check(call, tags, policy):
    count = 0
    for i, t in enumerate(call.turns):
        if t.speaker == "agent" and "pay_push" in tags[i]:
            count += 1
            if count > policy.max_pay_push_per_call:
                return [finding(policy, RULE_ID, i, "repeated attempts to push for payment")]
    return []