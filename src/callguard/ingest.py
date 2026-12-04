"""JSONL ingestion with schema validation and exactly-once de-duplication by call_id."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from .models import Call


@dataclass
class IngestReport:
    calls: list[Call]
    invalid: list[tuple[int, str]] = field(default_factory=list)   # (line number, reason)
    duplicates: int = 0          # identical re-deliveries, dropped
    conflicts: list[str] = field(default_factory=list)  # same call_id, different content: first kept, flagged


def parse_lines(lines) -> IngestReport:
    seen: dict[str, Call] = {}
    rep = IngestReport(calls=[])
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            call = Call.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as e:
            rep.invalid.append((n, str(e).splitlines()[0][:200]))
            continue
        prev = seen.get(call.call_id)
        if prev is None:
            seen[call.call_id] = call
            rep.calls.append(call)
        elif prev == call:
            rep.duplicates += 1
        else:
            rep.conflicts.append(call.call_id)
    return rep


def read_jsonl(path: str) -> IngestReport:
    with open(path, encoding="utf-8") as f:
        return parse_lines(f)


def write_jsonl(calls: list[Call], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in calls:
            f.write(c.model_dump_json() + "\n")
