"""Shared types for invariant modules.

Every invariant is a pure function check(call, tags, policy) -> list[Finding].
`tags[i]` is the set of intents perceived on turn i (from the classifier, or
from ground truth in tests). Invariants are formal properties over the turn
sequence: given correct tags they are exact, so any error is a perception error.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..config import Policy
from ..models import Call, Finding

Tags = Sequence[frozenset[str]]


class Invariant(Protocol):
    RULE_ID: str
    DESCRIPTION: str

    def check(self, call: Call, tags: Tags, policy: Policy) -> list[Finding]: ...


def finding(policy: Policy, rule_id: str, turn: int | None, evidence: str, source: str = "invariant") -> Finding:
    return Finding(rule_id=rule_id, severity=policy.severity[rule_id], turn_index=turn, evidence=evidence,
                   source=source)
