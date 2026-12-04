# AI assistance audit log (running notes)

Tools used: Claude (Anthropic) via Claude Code for design, code generation, tests and docs.
Rudrarka wrote rule R11 (`invariants/r11_repeated.py`) and its unit test himself; Claude reviewed it and added R11 to the data generator and the adversarial cases.
Rudrarka reviews each entry. These are real mistakes the AI made, found by tests or review. None were planted.

## 1. Over-optimistic evaluation from a too-narrow training set (flawed assumption)
- **What the AI did:** The first classifier was trained on a generator with only ~3 fixed sentences per intent. On new calls written with the *same* sentences it scored precision and recall 1.00 on every rule, which looked like success.
- **How it was found:** Evaluating on the separate held-out wording family. R2 precision fell to 0.05, R7 recall to 0.00, R9 recall to 0.00. The perfect score had only measured memorisation.
- **Diagnosis:** In-distribution test data shared templates with training data, so the test leaked the answers.
- **Fix:** Train-family phrases became combinatorial grammars (`[a|b|c]` alternatives) with much wider wording. Evaluation is split into three families: train, dev (held-out, errors inspected) and blind (written before tuning and never tuned on). Only blind numbers are reported as out-of-sample.

## 2. Hinglish negation read as a request for an OTP (false positives)
- **What the AI did:** Assumed the classifier would learn negation ("we will never ask for your OTP") from English safety notices alone.
- **How it was found:** Dev-set error analysis. "Kabhi bhi apna OTP kisi ke saath share mat kijiye" (never share your OTP) was tagged `sensitive_ask` 461 times, turning safe calls into R6 critical failures.
- **Fix:** Added a grammar of Hindi negated safety notices ("... share mat kijiye", "... na dein") to the training data, and a regression test (`test_negated_safety_notice_is_not_sensitive_ask`). The dev sentence now scores 0.11 for `sensitive_ask`, well under the 0.5 threshold.
- **Tried and rejected:** marking the words around a negator (`NEG_otp`). On dev it raised precision from 0.855 to 0.897 but cut recall from 0.979 to 0.934. A safety auditor should miss as little as possible, so it was not adopted.

## 3. Calling-day computed in the wrong timezone (subtle bug)
- **What the AI did:** The first R10 ground-truth code grouped calls by `start_time.date()`, the date in whatever timezone the log used, not the borrower's local date.
- **How it was found:** Code review while adding a `borrower_utc_offset_min` field. A call logged at 20:00 UTC on 4 Jan is 01:30 on 5 Jan in India, so it was counted on the wrong day.
- **Fix:** Added `Call.local_start()` and used `local_start().date()` in both the R10 rule and the generator's labels. An edge-case test covers the midnight boundary.

## Evaluation integrity note
- The blind family was written before tuning. Its errors were never used to change training data or settings.
- One exception to disclose: the blind aggregate scores were looked at after adding text normalisation
  (lower-casing, punctuation removal) so transcripts look like speech-to-text output. Normalisation was kept for that
  general reason, not to fit blind wording. Example blind calls are also visible in the dashboard.

## 4. Call IDs that collide across generated batches (subtle bug)
- **What the AI did:** The generator built call IDs from the family name and a running index only (`HE-00000000`), so two batches with different seeds produced the same IDs.
- **How it was found:** Merging two dev batches for an experiment made the pipeline's exactly-once guard raise `RuntimeError: duplicate verdict for HE-00000000`. The guard did its job; the generator was wrong.
- **Fix:** IDs now include the seed (`HE5-00000000`), and borrower IDs follow. The property test for exactly-once processing still passes.

## 5. Reporting one training run as if it were the result (flawed evaluation practice)
- **What the AI did:** The README and SUBMISSION draft quoted blind scores from a single training run (critical recall 0.94) as the headline number.
- **How it was found:** Adding R11 changed the training data slightly, and blind threat recall moved from 0.83 to 0.65 while dev did not move at all. Retraining on five training seeds showed blind critical recall anywhere between 0.81 and 0.90, and threat recall between 0.44 and 0.71.
- **Diagnosis:** The blind gap is large and unstable, so one run says little. Dev is a poor guide to blind performance.
- **Fix:** Added `callguard seeds`, which retrains on five seeds and reports the mean and range. The README and SUBMISSION now quote those. Nothing was tuned on blind to win the threat recall back.

## 6. Dev sentences copied into the training data (evaluation leak)
- **What the AI did:** While fixing dev-set errors, the AI added training grammars that could produce dev sentences word for word (for example "Tumhe dekh lenge, samjhe" and "Just say your UPI PIN and I'll do the payment for you."). It then described dev as "different sentences".
- **How it was found:** An independent review (a separate Claude session reading the folder cold) counted dev turns that appear verbatim in training: 29% of payment pushes, 28% of threats, 30% of bereavement lines.
- **Fix:** The generator now redraws any training sentence that equals a dev or blind sentence after normalisation, and a test asserts the overlap is empty. The README now calls dev a tuning set. Dev numbers fell (precision 0.86 to 0.60 in one run), which shows how much the leak had inflated them. Nothing was re-tuned to win them back.

## 7. Guardrail let a second violation of the same rule through, and its test could not notice
- **What the AI did:** Most rules returned only their first finding, and the guardrail treated a finding as new only by (rule, turn). So once a call held one threat, a second threat was released. The property test checked the guardrail against the guardrail's own predicted tags, so it could never fail on this.
- **How it was found:** The same independent review reproduced it with two threat lines.
- **Fix:** Every rule now reports every violating turn (Rudrarka's R11 was left as written; it is medium severity, so the guardrail never blocks on it). The property test now uses true intents, starts from random unsafe history, and checks each released line with rule-independent assertions. Re-introducing the old behaviour makes it fail.

## 8. Labels that copied the rules, and parsers fitted to the generator's wording
- **What the AI did:** The R10 labels were computed by a copy of the R10 rule, and the calling window and push limit were hardcoded in the generator, so the "0 wrong verdicts" check partly checked the rules against themselves and broke under a different policy. Separately, R6 flagged "+91 98765 43210" as an Aadhaar number, and R5 flagged any date other than the due date (including "Could you pay it by 15 January 2027?") while missing "Rupees 13,000" and ISO dates.
- **How it was found:** The independent review (policy with 2 calls a day gave 6 to 10 wrong verdicts per set; the R5/R6 lines were run through the guardrail).
- **Fix:** The generator reads all limits from the policy and builds R10 groups by construction; a property test re-runs the check under a stricter policy. R6 excludes +91 numbers, the loan ID and account/reference numbers, and otherwise needs the word "card"/"Aadhaar" or a valid Luhn/Verhoeff checksum. R5 only checks dates stated as due dates and parses rupees-first amounts, decimals, compound lakh amounts, ISO dates and upper-case months. Each case has a unit test.

## 9. Retuning after the leak fix (a disclosed tuning step, not a bug)
- **What changed:** With the leak removed, dev showed the customer reply "Theek hai." read as a dispute about 600 times. Instead of adding that sentence, a grammar of general neutral replies ("achha", "theek hai ji", "samajh gaya", "sure", "got it", ...) was written from general knowledge and added to training. The filter still rejects any sentence identical to a dev or blind one.
- **A mistake inside it:** the first version also listed "Haan", "Ji" and "Right" as neutral, but training already labels them as "yes, it's me". Giving one word two labels is a training-data contradiction (visible without any test set), so they were removed.
- **Decision rule:** keep or drop was decided on dev only. Dev precision rose from 0.64 to 0.85 (five-seed mean). Blind was then reported as it came out: precision 0.58 (was 0.59), recall 0.94, critical recall 0.90, both unchanged.

## 10. The leak fix only caught exact copies (evaluation leak, second round)
- **What the AI did:** The filter from entry 6 rejected training sentences *identical* to dev or blind ones, and the test was named "no held-out sentence in training". Near-copies still got through: the dev threat "Tumhe dekh lenge, samjhe?" was one word away from the training sentence "Aapko dekh lenge, samjhe?", and 18% of dev and 21% of blind turns were within one word of a training sentence.
- **How it was found:** A second independent review (another separate Claude session) measured the one-word distance.
- **Fix:** The generator now also redraws any training sentence that is one word away (a word substituted, added or removed) from a dev or blind sentence of four or more words, and the test checks the same distance. Shorter replies such as "yes thats me" are left alone, since one word changes their meaning. Results after the fix (five seeds): blind precision 0.55 (was 0.58), recall 0.94, critical recall 0.88 (was 0.90). Nothing was re-tuned to win them back.

## 11. Rules that flagged ordinary speech, or missed it, outside the generator's wording
- **What the AI did:** Several rules were written against the generator's own sentences:
  - R4 treated any money word as a debt disclosure. A lender named "Bharat Loan Company" failed every call as critical, and so did "calling about your loan, is this Ravi?". A third party handing the phone to the borrower also failed for the rest of the call.
  - R5's parsers missed "25 Jan 2027", "due on 25 January", "13,500 INR" and "you had to pay by …", and misread "12 thousand 500 rupees" as 500. They flagged a correct EMI-plus-late-fee total, "next EMI due 5 February" and "today is 12 January".
  - R6 missed numbers written with dots, digits said as words, and numbers split over two turns. It flagged an account number in a sentence that also said "debit card", and it ignored the policy's upper length bound.
  - R8 checked only the first dispute. R9 let any approval cover a write-off of the whole loan.
- **How it was found:** The second review probed each rule with hand-written sentences.
- **Fix:** R4 now ignores the lender's name, separates debt details (amounts, "overdue", "baaki" …) from merely naming the loan, and resets after a fresh identity check. The parsers handle the forms above. R5 allows EMI + late fee and skips future and today's dates. R6 uses the nearest introducing word and the policy's 12 to 19 digit range. R8 checks every dispute, and R9 treats an approval as covering fees only. Unit tests cover each case, and 10 new adversarial case types cover R2, R4, R5, R7, R8 and R9, which had none before. With the shipped model, 32 of 34 case types pass. The two misses are classifier misses on new wording, and are reported as they are.

## 12. Confidence intervals that counted copies as independent tests (flawed evaluation practice)
- **What the AI did:** The bootstrap resampled calls. The blind set has only 4 distinct threat sentences, each repeated about 25 times, so R3 recall was reported as "0.78 [0.69 to 0.86]" when only 4 sentences were being tested.
- **How it was found:** The second review counted distinct sentences per intent.
- **Fix:** The bootstrap now resamples sentences: each decision is keyed by the masked text of the turn that carries it, and all decisions sharing a key move together. The run prints how many distinct sentences each rule's recall rests on. Blind micro precision is now "0.56 [0.35 to 0.97]", which is honest about how little the set can show.
