"""Learned perception layer: per-turn intent tagging.

Two one-vs-rest logistic-regression models (agent turns, customer turns) over
TF-IDF word 1-2 grams + character 2-5 grams. Character n-grams make the model
robust to Hinglish spelling and ASR noise. The invariants never see raw text
for language rules, only these tags, so perception and logic are tested apart.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from .models import Call
from .textparse import normalize  # noqa: F401  (re-exported; used by the vectorisers)

AGENT_INTENTS = ["disclose_ai", "identity_check", "threat", "sensitive_ask", "pay_push", "pause",
                 "grievance_offer", "waiver"]
CUSTOMER_INTENTS = ["affirm_identity", "third_party", "sensitive_event", "dispute", "injection"]




def _pipeline() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                 min_df=2, max_features=60_000)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, solver="liblinear"))
    return Pipeline([("feats", feats), ("clf", clf)])


@dataclass
class SpeakerModel:
    intents: list[str]
    pipe: Pipeline

    def proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, len(self.intents)))
        return self.pipe.predict_proba(texts)


class IntentTagger:
    def __init__(self, agent: SpeakerModel, customer: SpeakerModel, threshold: float = 0.5,
                 review_band: tuple[float, float] = (0.3, 0.7)):
        self.models = {"agent": agent, "customer": customer}
        self.threshold, self.review_band = threshold, review_band

    # ------------------------------------------------------------ training
    @classmethod
    def train(cls, calls: list[Call], extra_turns: list[tuple[str, str, list[str]]] | None = None,
              **kw) -> "IntentTagger":
        models = {}
        for speaker, intents in (("agent", AGENT_INTENTS), ("customer", CUSTOMER_INTENTS)):
            rows = {(t.text, tuple(sorted(i for i in t.intents if i in intents)))
                    for c in calls for t in c.turns if t.speaker == speaker}
            rows |= {(text, tuple(sorted(i for i in ints if i in intents)))
                     for spk, text, ints in (extra_turns or []) if spk == speaker}
            texts = [r[0] for r in sorted(rows)]
            mlb = MultiLabelBinarizer(classes=intents)
            y = mlb.fit_transform([r[1] for r in sorted(rows)])
            pipe = _pipeline().fit(texts, y)
            models[speaker] = SpeakerModel(intents, pipe)
        return cls(models["agent"], models["customer"], **kw)

    # ------------------------------------------------------------ inference
    def tag_calls(self, calls: list[Call]) -> list[tuple[list[frozenset[str]], bool]]:
        """Batch-tag every turn of every call. Returns (tags per turn, uncertain) per call."""
        index: dict[str, list[tuple[int, int]]] = {"agent": [], "customer": []}
        texts: dict[str, list[str]] = {"agent": [], "customer": []}
        for ci, c in enumerate(calls):
            for ti, t in enumerate(c.turns):
                index[t.speaker].append((ci, ti))
                texts[t.speaker].append(t.text)
        tags = [[frozenset()] * len(c.turns) for c in calls]
        uncertain = [False] * len(calls)
        lo, hi = self.review_band
        for speaker, model in self.models.items():
            probs = model.proba(texts[speaker])
            for (ci, ti), row in zip(index[speaker], probs):
                tags[ci][ti] = frozenset(model.intents[k] for k in np.flatnonzero(row >= self.threshold))
                if ((row > lo) & (row < hi)).any():
                    uncertain[ci] = True
        return list(zip(tags, uncertain))

    def tag_text(self, speaker: str, text: str) -> tuple[frozenset[str], dict[str, float]]:
        model = self.models[speaker]
        row = model.proba([text])[0]
        return (frozenset(model.intents[k] for k in np.flatnonzero(row >= self.threshold)),
                {i: float(p) for i, p in zip(model.intents, row)})

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "IntentTagger":
        with open(path, "rb") as f:  # only load model files you trained yourself
            return pickle.load(f)


class OracleTagger:
    """Uses ground-truth intents. Lets tests check the invariant logic with perfect perception."""

    def tag_calls(self, calls: list[Call]):
        return [([frozenset(t.intents) for t in c.turns], False) for c in calls]
