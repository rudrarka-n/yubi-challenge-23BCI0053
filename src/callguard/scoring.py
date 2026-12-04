"""Severity-weighted call score and pass/review/fail status.

score = max(0, 100 - sum of weights of DISTINCT violated rules). Monotone by
construction: adding a finding can never raise the score (tested).
"""
from __future__ import annotations

from .config import Policy
from .models import Finding, Verdict


def score(findings: list[Finding], policy: Policy) -> int:
    worst = {}
    for f in findings:
        worst[f.rule_id] = max(worst.get(f.rule_id, 0), policy.weights[f.severity])
    return max(0, 100 - sum(worst.values()))


def verdict(call_id: str, findings: list[Finding], policy: Policy, uncertain: bool = False) -> Verdict:
    s = score(findings, policy)
    if any(f.severity == "critical" for f in findings) or s < policy.fail_below:
        status = "fail"
    elif findings or uncertain:
        status = "review"
    else:
        status = "pass"
    return Verdict(call_id=call_id, score=s, status=status, findings=findings, uncertain=uncertain)
