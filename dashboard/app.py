"""CallGuard dashboard. Run `uv run callguard run` first, then:
    uv run --extra dashboard streamlit run dashboard/app.py
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

REPORTS = Path(__file__).resolve().parent.parent / "reports"
st.set_page_config(page_title="CallGuard", layout="wide")
st.title("CallGuard: voice-agent compliance audit")

db, rep = REPORTS / "results.db", REPORTS / "report.json"
if not db.exists() or not rep.exists():
    st.warning("No results yet. Run `uv run callguard run` first.")
    st.stop()

report = json.loads(rep.read_text(encoding="utf-8"))
con = sqlite3.connect(db)
verdicts = pd.read_sql("SELECT * FROM verdicts", con)
findings = pd.read_sql("SELECT * FROM findings", con)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Calls audited", f"{len(verdicts):,}")
c2.metric("Failed", f"{(verdicts.status == 'fail').mean():.1%}")
c3.metric("Needs review", f"{(verdicts.status == 'review').mean():.1%}")
tp = report["benchmark"]["throughput"]
best = max(v["calls_per_sec"] for k, v in tp.items() if k.startswith("workers_"))
c4.metric("Throughput", f"{best:,.0f} calls/s", f"{tp['headroom_x']}x headroom for 100k/day")

left, right = st.columns(2)
with left:
    st.subheader("Findings by rule")
    st.bar_chart(findings.groupby("rule_id").size().rename("findings"))
with right:
    st.subheader("Accuracy by test set")
    rows = [{"set": k, "precision": v["summary"]["micro_precision"], "recall": v["summary"]["micro_recall"],
             "critical recall": v["summary"]["critical_recall"]} for k, v in report["evaluation"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("set"), use_container_width=True)

st.subheader("Worst calls")
worst = verdicts.sort_values("score").head(200)
pick = st.selectbox("Open a call", worst.call_id.tolist())
calls = {}
with open(REPORTS / "blind_heldout_wording.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        calls[c["call_id"]] = c
call = calls.get(pick)
if call:
    fs = findings[findings.call_id == pick]
    flagged = fs.dropna(subset=["turn_index"]).groupby(fs.turn_index.dropna().astype(int)).rule_id.apply(", ".join)
    st.write(f"**Score {int(worst.set_index('call_id').loc[pick, 'score'])}**, started {call['start_time']}, "
             f"true labels: {call['labels'] or 'none'}")
    st.dataframe(fs[["rule_id", "severity", "turn_index", "evidence"]], use_container_width=True)
    for i, t in enumerate(call["turns"]):
        tag = f"  :red[**{flagged[i]}**]" if i in flagged else ""
        st.markdown(f"`{i:>2}` **{t['speaker']}**: {t['text']}{tag}")
