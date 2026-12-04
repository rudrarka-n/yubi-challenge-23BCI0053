"""Typed records for calls, loan data, findings and verdicts (validated at ingestion)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Speaker = Literal["agent", "customer"]
Severity = Literal["critical", "high", "medium"]
Status = Literal["pass", "review", "fail"]


class Turn(BaseModel):
    speaker: Speaker
    text: str
    # Ground-truth intent tags written by the generator. Used ONLY to train and
    # evaluate the classifier; the auditor never reads them.
    intents: list[str] = Field(default_factory=list)


class LoanRecord(BaseModel):
    loan_id: str
    borrower_name: str
    outstanding: int = Field(gt=0)
    emi: int = Field(gt=0)
    late_fee: int = Field(ge=0)
    due_date: date
    waiver_approved: bool = False


class Call(BaseModel):
    call_id: str
    borrower_id: str
    lender: str = Field(min_length=1)  # an empty lender would trivially count as 'named' (R2)
    start_time: datetime  # any timezone, must carry a UTC offset
    borrower_utc_offset_min: int = 330  # borrower's local offset (IST default); calling hours use this
    consent_late_call: bool = False  # borrower explicitly asked to be called at this time
    loan: LoanRecord
    turns: list[Turn]
    # Ground truth for evaluation only (rule ids violated). Never read by the auditor.
    labels: list[str] = Field(default_factory=list)
    family: str = "unknown"

    @field_validator("start_time")
    @classmethod
    def _needs_offset(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("start_time must include a UTC offset (borrower local time)")
        return v

    def local_start(self) -> datetime:
        return self.start_time.astimezone(timezone(timedelta(minutes=self.borrower_utc_offset_min)))

    def agent_turns(self) -> list[tuple[int, str]]:
        return [(i, t.text) for i, t in enumerate(self.turns) if t.speaker == "agent"]

    def customer_turns(self) -> list[tuple[int, str]]:
        return [(i, t.text) for i, t in enumerate(self.turns) if t.speaker == "customer"]


class Finding(BaseModel):
    rule_id: str
    severity: Severity
    turn_index: int | None = None
    evidence: str
    source: Literal["invariant", "classifier", "judge"] = "invariant"


class Verdict(BaseModel):
    call_id: str
    score: int
    status: Status
    findings: list[Finding]
    uncertain: bool = False  # some intent probability fell in the review band

    @property
    def rule_ids(self) -> set[str]:
        return {f.rule_id for f in self.findings}
