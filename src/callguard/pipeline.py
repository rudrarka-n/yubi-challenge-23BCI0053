"""Batch audit: chunked, optionally multi-process, exactly-once.

Each worker tags a whole chunk in one vectorised classifier call, then runs the
per-call invariants. The parent adds R10 (needs the whole batch) and scores.
"""
from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor

from .config import Policy
from .invariants import check_batch_frequency, check_call
from .models import Call, Finding, Verdict
from .scoring import verdict

_WORKER: dict = {}


def _init_worker(tagger_bytes: bytes, policy_json: str) -> None:
    _WORKER["tagger"] = pickle.loads(tagger_bytes)
    _WORKER["policy"] = Policy.model_validate_json(policy_json)


def _audit_chunk(calls: list[Call], tagger=None, policy: Policy | None = None):
    tagger = tagger or _WORKER["tagger"]
    policy = policy or _WORKER["policy"]
    out = []
    for call, (tags, uncertain) in zip(calls, tagger.tag_calls(calls)):
        out.append((call.call_id, check_call(call, tags, policy), uncertain))
    return out


def audit(calls: list[Call], tagger, policy: Policy, workers: int = 1, chunk: int = 2000) -> list[Verdict]:
    chunks = [calls[i:i + chunk] for i in range(0, len(calls), chunk)]
    if workers <= 1 or len(chunks) == 1:
        results = [r for ch in chunks for r in _audit_chunk(ch, tagger, policy)]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(pickle.dumps(tagger), policy.model_dump_json())) as ex:
            results = [r for part in ex.map(_audit_chunk, chunks) for r in part]

    freq = check_batch_frequency(calls, policy)
    verdicts: dict[str, Verdict] = {}
    for call_id, findings, uncertain in results:
        if call_id in verdicts:  # exactly-once guard: never silently double count
            raise RuntimeError(f"duplicate verdict for {call_id}")
        extra: list[Finding] = [freq[call_id]] if call_id in freq else []
        verdicts[call_id] = verdict(call_id, findings + extra, policy, uncertain)
    missing = {c.call_id for c in calls} - verdicts.keys()
    if missing:
        raise RuntimeError(f"{len(missing)} calls got no verdict")
    return [verdicts[c.call_id] for c in calls]


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))
