"""R1: calls only inside the calling window (borrower local time) unless the borrower asked."""
from .base import finding

RULE_ID = "R1"
DESCRIPTION = "Calls only 8 am to 7 pm borrower local time, unless the borrower asked for another time"


def check(call, tags, policy):
    local = call.local_start()
    w = policy.calling_window
    hour = local.hour + local.minute / 60 + local.second / 3600
    if w.start_hour <= hour < w.end_hour or call.consent_late_call:
        return []
    return [finding(policy, RULE_ID, None, f"call started {local:%H:%M} borrower local time without consent")]
