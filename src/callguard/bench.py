"""Throughput and latency benchmarks."""
from __future__ import annotations

import platform
import time

import numpy as np

from .config import Policy
from .guardrail import GuardSession
from .invariants import check_call
from .pipeline import audit


def _pct(xs) -> dict:
    a = np.asarray(xs)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "max": round(float(a.max()), 3)}


def throughput(calls, tagger, policy: Policy, workers: int) -> dict:
    out = {"calls": len(calls)}
    for w in sorted({1, workers}):
        t0 = time.perf_counter()
        audit(calls, tagger, policy, workers=w)
        dt = time.perf_counter() - t0
        out[f"workers_{w}"] = {"seconds": round(dt, 2), "calls_per_sec": round(len(calls) / dt, 1),
                               "calls_per_day_capacity": int(len(calls) / dt * 86_400)}
    best = max(v["calls_per_sec"] for k, v in out.items() if k.startswith("workers_"))
    # 100k calls inside the 11-hour legal calling window, with a 3x peak factor
    need = 100_000 / (11 * 3600) * 3
    out["required_peak_calls_per_sec_for_100k_day"] = round(need, 2)
    out["headroom_x"] = round(best / need, 1)
    return out


def per_call_latency(calls, tagger, policy: Policy) -> dict:
    """Single-call (unbatched) audit latency in ms: what one call costs on arrival."""
    lat = []
    for c in calls:
        t0 = time.perf_counter()
        tags, _ = tagger.tag_calls([c])[0]
        check_call(c, tags, policy)
        lat.append((time.perf_counter() - t0) * 1000)
    return _pct(lat)


def guardrail_latency(calls, tagger, policy: Policy) -> dict:
    """Per-utterance pre-speech check latency in ms (replays agent turns through the guardrail)."""
    lat, blocked = [], 0
    for c in calls:
        s = GuardSession(call=c.model_copy(update={"turns": []}), tagger=tagger, policy=policy)
        for t in c.turns:
            if t.speaker == "customer":
                s.customer_says(t.text)
            else:
                d = s.agent_proposes(t.text)
                lat.append(d.latency_ms)
                blocked += d.blocked
    return {**_pct(lat), "utterances": len(lat), "blocked": blocked}


def environment() -> dict:
    import os
    return {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(), "cpus": os.cpu_count()}
