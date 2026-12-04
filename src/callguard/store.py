"""SQLite result store. call_id is the primary key, so a verdict can be written once only."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .models import Verdict

SCHEMA = """
CREATE TABLE IF NOT EXISTS verdicts (call_id TEXT PRIMARY KEY, score INTEGER, status TEXT, uncertain INTEGER,
                                     family TEXT, start_time TEXT, labels TEXT);
CREATE TABLE IF NOT EXISTS findings (call_id TEXT REFERENCES verdicts(call_id), rule_id TEXT, severity TEXT,
                                     turn_index INTEGER, evidence TEXT, source TEXT);
"""


def write(path: str | Path, verdicts: list[Verdict], calls_by_id: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    with con:
        for v in verdicts:
            c = calls_by_id[v.call_id]
            con.execute("INSERT INTO verdicts VALUES (?,?,?,?,?,?,?)",
                        (v.call_id, v.score, v.status, int(v.uncertain), c.family, c.start_time.isoformat(),
                         ",".join(c.labels)))
            con.executemany("INSERT INTO findings VALUES (?,?,?,?,?,?)",
                            [(v.call_id, f.rule_id, f.severity, f.turn_index, f.evidence, f.source)
                             for f in v.findings])
    con.close()
