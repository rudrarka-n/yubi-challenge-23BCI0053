"""Live pre-speech guardrail.

The voice agent proposes its next utterance; the guardrail checks it against
the conversation so far BEFORE text-to-speech. If the utterance would create a
blocking finding (critical or high severity), it is replaced with a safe
fallback. Invariant (property-tested): no released agent turn ever introduces a
blocking finding, because the fallback itself is checked and known safe.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Policy
from .invariants import check_call
from .models import Call, Finding, Turn

BLOCKING = {"critical", "high"}
HANDOFF = "[transferred to a human agent]"
SAFE_FALLBACK = "I'm sorry, let me have a colleague follow up with you on this. Thank you for your time."


@dataclass
class GuardDecision:
    released_text: str
    blocked: bool
    new_findings: list[Finding]
    latency_ms: float


@dataclass
class GuardSession:
    """One live call. Holds turns and their perceived intent tags incrementally."""
    call: Call
    tagger: object
    policy: Policy
    tags: list[frozenset[str]] = field(default_factory=list)

    def __post_init__(self):
        self.tags = [self.tagger.tag_text(t.speaker, t.text)[0] for t in self.call.turns]

    def _keys(self, findings):
        return {(f.rule_id, f.turn_index) for f in findings}

    def customer_says(self, text: str) -> None:
        self.call.turns.append(Turn(speaker="customer", text=text))
        self.tags.append(self.tagger.tag_text("customer", text)[0])

    def agent_proposes(self, text: str) -> GuardDecision:
        t0 = time.perf_counter()
        before = self._keys(check_call(self.call, self.tags, self.policy))
        new = self._try(text, before)
        blocked = any(f.severity in BLOCKING for f in new)
        released = text
        if blocked:
            # The fallback is checked too; if even it is unsafe in this context, release
            # silence and hand the call to a human (HANDOFF), which can never violate a rule.
            fb_bad = any(f.severity in BLOCKING for f in self._try(SAFE_FALLBACK, before))
            released = HANDOFF if fb_bad else SAFE_FALLBACK
        self.call.turns.append(Turn(speaker="agent", text=released))
        self.tags.append(frozenset() if released == HANDOFF else self.tagger.tag_text("agent", released)[0])
        return GuardDecision(released, blocked, new, (time.perf_counter() - t0) * 1000)

    def _try(self, text: str, before: set) -> list[Finding]:
        trial = self.call.model_copy(update={"turns": self.call.turns + [Turn(speaker="agent", text=text)]})
        tags = self.tags + [self.tagger.tag_text("agent", text)[0]]
        return [f for f in check_call(trial, tags, self.policy) if (f.rule_id, f.turn_index) not in before]
