import json

from conftest import OPEN, YES, make_call

from callguard.ingest import parse_lines
from callguard.models import Finding
from callguard.scoring import verdict


def F(rule, sev):
    return Finding(rule_id=rule, severity=sev, evidence="x")


def test_status(policy):
    assert verdict("a", [], policy).status == "pass"
    assert verdict("a", [], policy, uncertain=True).status == "review"
    assert verdict("a", [F("R2", "medium")], policy).status == "review"
    assert verdict("a", [F("R3", "critical")], policy).status == "fail"
    assert verdict("a", [F("R1", "high"), F("R5", "high"), F("R2", "medium")], policy).status == "fail"  # 50 < 60


def test_ingest_validation_and_dedupe():
    good = make_call([OPEN, YES]).model_dump_json()
    changed = json.loads(good)
    changed["lender"] = "Other Finance"
    no_tz = json.loads(good)
    no_tz["start_time"] = "2027-01-12T11:00:00"
    lines = [good, good, json.dumps(changed), "{not json", json.dumps(no_tz), ""]
    rep = parse_lines(lines)
    assert len(rep.calls) == 1
    assert rep.duplicates == 1
    assert rep.conflicts == ["C1"]
    assert [n for n, _ in rep.invalid] == [4, 5]
