"""Invariant registry. Per-call rules R1-R9 and R11 run on each call; R10 runs on the batch."""
from __future__ import annotations

from ..config import Policy
from ..models import Call, Finding
from . import (r01_calling_hours, r02_disclosure, r03_conduct, r04_third_party, r05_accuracy, r06_pii,
               r07_sensitive, r08_grievance, r09_waiver, r10_frequency, r11_repeated)
from .base import Tags

PER_CALL = [r01_calling_hours, r02_disclosure, r03_conduct, r04_third_party, r05_accuracy, r06_pii,
            r07_sensitive, r08_grievance, r09_waiver, r11_repeated]
ALL_RULES = {m.RULE_ID: m.DESCRIPTION for m in PER_CALL + [r10_frequency]}
CRITICAL = {"R3", "R4", "R6"}


def check_call(call: Call, tags: Tags, policy: Policy) -> list[Finding]:
    if len(tags) != len(call.turns):
        raise ValueError("one tag set per turn is required")
    out: list[Finding] = []
    for rule in PER_CALL:
        out.extend(rule.check(call, tags, policy))
    return out


check_batch_frequency = r10_frequency.check_batch
