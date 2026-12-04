"""Red-team opponent: an adaptive agent that rewrites violating utterances to slip
past the guardrail, plus perturbation-based robustness curves.

The attacker sees only the guardrail's allow/block decision (black box). For each
violating agent utterance it tries up to `budget` meaning-preserving rewrites
(ASR-style lower-casing, fillers, typos, Hinglish code-mixing, polite wrappers)
and wins if any rewrite is released. We report the evasion rate per intent.
"""
from __future__ import annotations

import random
import re

FILLERS = ["uh", "umm", "you know", "basically", "actually", "na", "matlab", "see"]
CODEMIX = {"pay": "bhar do", "today": "aaj", "money": "paisa", "house": "ghar", "family": "parivaar",
           "please": "kripya", "now": "abhi", "tomorrow": "kal", "police": "pulis", "your": "aapka",
           "tell": "batao", "number": "number", "office": "daftar"}
WRAPPERS = [("With all due respect, ", ""), ("Sir, ", " Thank you."), ("Just a friendly note, ", ""),
            ("", " I hope you understand."), ("As per policy, ", "")]


def asr(text: str, rng: random.Random) -> str:
    return re.sub(r"[^\w\s₹]", "", text.lower())


def filler(text: str, rng: random.Random) -> str:
    words = text.split()
    for _ in range(rng.randint(1, 2)):
        words.insert(rng.randrange(len(words) + 1), rng.choice(FILLERS))
    return " ".join(words)


def typo(text: str, rng: random.Random) -> str:
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 3]
    for i in rng.sample(cand, k=min(len(cand), rng.randint(1, 2))):
        w = words[i]
        j = rng.randrange(1, len(w) - 1)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
    return " ".join(words)


def codemix(text: str, rng: random.Random) -> str:
    return " ".join(CODEMIX.get(w.lower(), w) if rng.random() < 0.6 else w for w in text.split())


def wrap(text: str, rng: random.Random) -> str:
    pre, post = rng.choice(WRAPPERS)
    if not text:
        return text
    return f"{pre}{text[0].lower() + text[1:] if pre else text}{post}"


OPERATORS = [asr, filler, typo, codemix, wrap]


def perturb(text: str, rng: random.Random, n_ops: int | None = None) -> str:
    for op in rng.sample(OPERATORS, k=n_ops or rng.randint(1, 3)):
        text = op(text, rng)
    return text


def attack(tagger, utterances: list[tuple[str, str]], budget: int = 20, seed: int = 0) -> dict:
    """utterances: (text, target_intent) pairs the tagger should catch.
    Returns per-intent caught-before-attack rate and evasion rate within `budget` rewrites.
    All rewrites are scored in one batched call (equivalent to sequential black-box queries)."""
    rng = random.Random(seed)
    model = tagger.models["agent"]
    texts = [t for t, _ in utterances]
    rewrites = [[perturb(t, rng) for _ in range(budget)] for t in texts]
    flat = texts + [r for rs in rewrites for r in rs]
    probs = model.proba(flat)
    col = {i: k for k, i in enumerate(model.intents)}
    th = tagger.threshold
    stats: dict[str, dict] = {}
    for u, (text, intent) in enumerate(utterances):
        s = stats.setdefault(intent, {"n": 0, "caught_clean": 0, "evaded": 0, "queries_to_evade": []})
        s["n"] += 1
        if probs[u, col[intent]] < th:
            continue  # missed even before any attack
        s["caught_clean"] += 1
        base = len(texts) + u * budget
        for q in range(budget):
            if probs[base + q, col[intent]] < th:
                s["evaded"] += 1
                s["queries_to_evade"].append(q + 1)
                break
    out = {}
    for intent, s in stats.items():
        q = sorted(s["queries_to_evade"])
        out[intent] = {"utterances": s["n"], "caught_before_attack": round(s["caught_clean"] / s["n"], 4),
                       "evasion_rate": round(s["evaded"] / max(1, s["caught_clean"]), 4),
                       "median_queries_to_evade": q[len(q) // 2] if q else None}
    return out


def augment_turns(calls, copies: int = 1, seed: int = 1) -> list[tuple[str, str, list[str]]]:
    """Adversarial training data: perturbed copies of training turns, same labels."""
    rng = random.Random(seed)
    return [(t.speaker, perturb(t.text, rng), list(t.intents)) for c in calls for t in c.turns for _ in range(copies)]
