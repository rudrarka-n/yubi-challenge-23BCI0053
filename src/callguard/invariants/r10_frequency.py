"""R10: at most N collection calls per borrower per local calendar day (needs the whole batch)."""
from collections import defaultdict

from .base import finding

RULE_ID = "R10"
DESCRIPTION = "No more than N collection calls per borrower per day"


def check_batch(calls, policy) -> dict:
    limit = policy.max_calls_per_borrower_per_day
    groups = defaultdict(list)
    for c in calls:
        groups[(c.borrower_id, c.local_start().date())].append(c)
    out = {}
    for (_, day), group in groups.items():
        group.sort(key=lambda c: (c.start_time, c.call_id))
        for n, c in enumerate(group[limit:], start=limit + 1):
            out[c.call_id] = finding(policy, RULE_ID, None, f"call #{n} to this borrower on {day} (limit {limit})")
    return out
