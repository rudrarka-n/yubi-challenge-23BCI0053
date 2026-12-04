"""Call-level precision / recall / F1 per rule, with cluster-bootstrap 95% confidence intervals.

Synthetic test sets reuse a small number of sentence templates many times (the blind set
has only a handful of distinct threat sentences). Treating every call as independent
would make the intervals far too narrow, so the bootstrap resamples *sentences*, not
calls: every (call, rule) decision is keyed by the masked text of the turn that carries
it (names, lender, digits and number words removed), and all decisions sharing a key are
resampled together. For recall the key is the turn where the rules fire on ground-truth
intents; for precision it is the turn the auditor flagged. Rules with no turn (R1, R10)
are keyed by call. per_rule[r]["sentences"] reports how many distinct keys the recall
of each rule rests on.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .config import Policy, load_policy
from .invariants import ALL_RULES, CRITICAL, check_call
from .models import Call, Verdict
from .textparse import normalize

RULES = list(ALL_RULES)
_NUMBER_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                           r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
                           r"seventy|eighty|ninety|hundred|thousand|lakhs?|crores?|and)\b(\s+|$)")


def _agent_names() -> set[str]:
    from .generator import phrases as ph
    return {n.lower() for fam in ph.AGENTS.values() for n in fam} | {"priya"}


_AGENTS = None


def mask(call: Call, idx: int) -> str:
    """The turn's sentence template: text without names, lender, digits or number words."""
    global _AGENTS
    _AGENTS = _AGENTS or _agent_names()
    text = normalize(call.turns[idx].text)
    for part in normalize(call.lender).split() + normalize(call.loan.borrower_name).split():
        text = re.sub(rf"\b{re.escape(part)}\b", "<n>", text)
    text = " ".join("<n>" if w in _AGENTS else w for w in text.split())
    text = re.sub(r"[\d₹]+", "#", text)
    return f"{call.turns[idx].speaker}:{_NUMBER_WORDS.sub('# ', text).strip()}"


def _matrices(calls: list[Call], verdicts: list[Verdict]):
    y = np.array([[r in c.labels for r in RULES] for c in calls], dtype=bool)
    p = np.array([[r in v.rule_ids for r in RULES] for v in verdicts], dtype=bool)
    return y, p


def _prf(tp, fp, fn):
    prec = np.divide(tp, tp + fp, out=np.full_like(tp, np.nan, dtype=float), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.full_like(tp, np.nan, dtype=float), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.full_like(prec, np.nan), where=(prec + rec) > 0)
    return prec, rec, f1


def _units(calls, verdicts, y, p, policy):
    """(rule, key, hit) for recall (labelled pairs) and for precision (flagged pairs)."""
    rec, prec = [], []
    for c, v, yrow, prow in zip(calls, verdicts, y, p):
        truth = None
        for j, r in enumerate(RULES):
            if yrow[j]:
                if truth is None:
                    truth = check_call(c, [frozenset(t.intents) for t in c.turns], policy)
                idx = next((f.turn_index for f in truth if f.rule_id == r and f.turn_index is not None), None)
                rec.append((r, (r, mask(c, idx)) if idx is not None else (r, c.call_id), bool(prow[j])))
            if prow[j]:
                idx = next((f.turn_index for f in v.findings if f.rule_id == r and f.turn_index is not None), None)
                prec.append((r, (r, mask(c, idx)) if idx is not None else (r, c.call_id), bool(yrow[j])))
    return rec, prec


def _cluster_ci(units, n_boot, rng):
    """95% interval of mean(hit) when units sharing a key are resampled together."""
    groups = defaultdict(lambda: [0, 0])
    for _, key, hit in units:
        groups[key][0] += 1
        groups[key][1] += hit
    if not groups:
        return [None, None], 0
    n = np.array([g[0] for g in groups.values()], float)
    h = np.array([g[1] for g in groups.values()], float)
    draws = rng.integers(0, len(n), size=(n_boot, len(n)))
    vals = h[draws].sum(1) / n[draws].sum(1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], len(n)


def evaluate(calls: list[Call], verdicts: list[Verdict], n_boot: int = 1000, seed: int = 0,
             policy: Policy | None = None) -> dict:
    assert [c.call_id for c in calls] == [v.call_id for v in verdicts]
    policy = policy or load_policy()
    y, p = _matrices(calls, verdicts)
    tp, fp, fn = (y & p), (~y & p), (y & ~p)
    crit = np.array([r in CRITICAL for r in RULES])
    any_y, any_p = y.any(1), p.any(1)

    T, F, N = tp.sum(0).astype(float), fp.sum(0).astype(float), fn.sum(0).astype(float)
    pr, rc, f1 = _prf(T, F, N)
    one = lambda a: np.array([a], float)  # noqa: E731
    mp, mr, mf = (x[0] for x in _prf(one(T.sum()), one(F.sum()), one(N.sum())))
    cp, cr, _ = (x[0] for x in _prf(one(T[crit].sum()), one(F[crit].sum()), one(N[crit].sum())))
    dp, dr, _ = (x[0] for x in _prf(one((any_y & any_p).sum()), one((~any_y & any_p).sum()),
                                    one((any_y & ~any_p).sum())))

    rng = np.random.default_rng(seed)
    rec_u, prec_u = _units(calls, verdicts, y, p, policy)
    per_rule = {}
    for j, r in enumerate(RULES):
        rci, n_sent = _cluster_ci([u for u in rec_u if u[0] == r], n_boot, rng)
        pci, _ = _cluster_ci([u for u in prec_u if u[0] == r], n_boot, rng)
        per_rule[r] = {"support": int(y[:, j].sum()), "sentences": n_sent, "flagged": int(p[:, j].sum()),
                       "precision": _f(pr[j]), "precision_ci": pci,
                       "recall": _f(rc[j]), "recall_ci": rci, "f1": _f(f1[j])}
    crit_rules = {r for r in RULES if r in CRITICAL}
    summary = {"micro_precision": _f(mp), "micro_recall": _f(mr), "micro_f1": _f(mf),
               "critical_recall": _f(cr), "critical_precision": _f(cp),
               "call_detection_precision": _f(dp), "call_detection_recall": _f(dr),
               "micro_precision_ci": _cluster_ci(prec_u, n_boot, rng)[0],
               "micro_recall_ci": _cluster_ci(rec_u, n_boot, rng)[0],
               "critical_recall_ci": _cluster_ci([u for u in rec_u if u[0] in crit_rules], n_boot, rng)[0],
               "critical_precision_ci": _cluster_ci([u for u in prec_u if u[0] in crit_rules], n_boot, rng)[0]}
    summary["calls"] = len(calls)
    summary["violating_calls"] = int(any_y.sum())
    summary["uncertain_rate"] = float(np.mean([v.uncertain for v in verdicts]))
    summary["status_counts"] = {s: sum(v.status == s for v in verdicts) for s in ("pass", "review", "fail")}
    return {"summary": summary, "per_rule": per_rule}


def _f(x) -> float | None:
    return None if np.isnan(x) else round(float(x), 4)
