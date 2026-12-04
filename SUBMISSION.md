# SUBMISSION

**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Rudrarka Nath
**Institution & Roll Identifier:** Vellore Institute of Technology Vellore | 23BCI0053
**GitHub Repository Link:** https://github.com/rudrarka-n/yubi-challenge-23BCI0053
**Target Commit Hash:** 18036509bdb234b4ecb5b6802fbde0d103f60239

## 1. Problem Definition
An AI collections agent makes about 100,000 calls a day under RBI recovery and AI-safety rules. Every call must be audited, and unsafe lines stopped before the borrower hears them. CallGuard checks eleven rules (R1–R11), from calling hours to repeated payment pressure.

## 2. Solution Approach with usecase
Use case: a lender's compliance team supervising its AI agent.
1. Each night, the team runs `callguard audit calls.jsonl` on the day's calls.
2. Every call gets a score and a pass / review / fail status, with the rule, turn and evidence for each finding.
3. Review calls go to the Claude judge or a human.
4. During live calls, the guardrail checks each proposed agent line first and replaces unsafe ones.

**Trade-off:** TF-IDF with logistic regression rather than an LLM: offline, free and about 5 ms per call, but weaker on unseen phrasing. Uncertain calls go to review.

## 3. User Interface Design wherever applicable
- **CLI:** `run`, `audit`, `generate`, `seeds`, `guard-demo`.
- **Live demo** of blocked lines and their replacements; **Streamlit dashboard** of findings and worst calls.

## 4. System Architecture & Technical Approach
**Formulation:** a call is a sequence of turns; a classifier maps each turn to a set of intents; each rule is a pure predicate over (turns, intents, loan record, policy). Ingest → perceive → check rules → score → SQLite.

- **Rules:** R4 is an identity state machine; R7/R8 are temporal; R10 counts per borrower-local day. R5 parses amounts and four date formats exactly; R6 uses Luhn/Verhoeff checksums.
- **Perception:** agent and customer models over word and character n-grams; linear, so milliseconds per call.
- **Scoring:** 100 minus severity weights; any critical finding means *fail*.
- **Concurrency:** chunked process pool; SQLite primary key for idempotent writes.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed and property-tested:** exactly one verdict per call; parallel equals serial; rules agree with injected labels under two policies; no training sentence equals, or is one word from, a dev or blind one; R1 correct across time zones; monotone scores; the guardrail never releases a blocking line, checked against true intents.

**Edge suite:** 34 adversarial case types: boundaries, UTC-logged calls, amounts in words, year-less dates, negated OTP warnings, prompt injection, phone hand-overs, one over each limit.

## 6. Empirical Benchmarks & Performance Metrics
Environment: 4-core Linux container; Windows 11, i7-12700H. Data: synthetic calls with injected violations. Mean (range) over five training seeds:

| Set | Precision | Recall | Critical recall |
|---|---|---|---|
| Dev (tuning set) | 0.87 (0.84–0.95) | 0.99 (0.95–1.00) | 1.00 |
| **Blind, never tuned on** | **0.55 (0.50–0.59)** | **0.94 (0.92–0.95)** | **0.88 (0.81–0.92)** |

Blind reuses few sentences, so intervals resample sentences, not calls: precision 0.56 [0.35–0.97].

- **Adversarial:** 32 of 34 case types correct; both misses are unseen wording.
- **Throughput:** 1,400 to 2,100 calls/s; 100k calls a day needs 7.6 calls/s at a 3x peak.
- **Latency:** p50 5–7 ms per call; the guardrail adds about 5 ms per line.
- **Red team:** a black-box rewriter slips about 2 of 3 threat lines past the classifier.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** exact rules over learned ones (auditable, but only as good as perception); recall over precision (a missed threat costs more than a review).
- **At 10x (about 76 calls/s):** compute still fits. Bottlenecks: SQLite's single writer (move to Postgres, shard by date) and the review queue (37% of blind calls; use Haiku as judge, or sample for humans).
- **Weak points:** unseen-wording precision, threat (R3) and grievance (R8) recall; the guardrail blocks only critical/high findings.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Claude Code (Anthropic, Claude Opus) generated most of the design, code, tests and docs. I wrote parts of the code myself, including rule R11 (repeated payment pressure), its policy settings and its tests. I reviewed and ran the rest. Full log: `docs/ai_audit_log.md`.

1. **Evaluation leak.** While fixing dev errors, the AI added training sentences copying dev ones, then near-copies. Two independent reviews caught them.
   - *Fix:* the generator rejects training sentences equal to, or one word from, held-out ones; a test enforces it.
2. **Guardrail bypass.** Rules returned only their first finding, so a second threat was released. The test used the guardrail's own tags, so it could not fail.
   - *Fix:* rules report every violating turn; the test now uses true intents.
3. **Time-zone bug.** R10 used `start_time.date()`; a call logged at 20:00 UTC is 01:30 the next day in India.
   - *Fix:* `Call.local_start()`, plus a midnight test.
