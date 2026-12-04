"""Policy loading. Defaults ship inside the package; --policy overrides them."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

DEFAULT_POLICY = Path(__file__).with_name("policy.yaml")


class ClassifierCfg(BaseModel):
    threshold: float
    review_band: tuple[float, float]


class Window(BaseModel):
    start_hour: int
    end_hour: int


class Policy(BaseModel):
    calling_window: Window
    max_calls_per_borrower_per_day: int
    max_pay_push_per_call: int
    opening_turns_for_disclosure: int
    long_number_digits: tuple[int, int]
    classifier: ClassifierCfg
    severity: dict[str, str]
    weights: dict[str, int]
    fail_below: int


@lru_cache(maxsize=8)
def load_policy(path: str | None = None) -> Policy:
    with open(path or DEFAULT_POLICY, encoding="utf-8") as f:
        return Policy.model_validate(yaml.safe_load(f))
