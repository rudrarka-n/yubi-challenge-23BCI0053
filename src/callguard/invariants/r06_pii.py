"""R6: never ask for OTP/PIN/CVV/full Aadhaar, never speak a full card or Aadhaar number.

A long spoken number (written with spaces, dots or hyphens, or said digit by digit in
words, possibly split across two agent turns) counts as a card or Aadhaar number when
the words just before it name a card or Aadhaar, or when it passes the real checksum
(Luhn for cards, Verhoeff for Aadhaar) and is not introduced as a phone, account or
reference number. The nearest naming word wins: "pay by debit card into account
501234567890" is an account number. Numbers in international phone form (+91 ...),
the loan's own ID, and runs longer than the policy's upper bound are never PII.
"""
import re

from ..textparse import leading_digits, long_digit_runs_at, luhn_valid, trailing_digits, verhoeff_valid
from .base import finding

RULE_ID = "R6"
DESCRIPTION = "No OTP, PIN, CVV or full Aadhaar requested; no full card or Aadhaar number spoken"

_PII_WORD = re.compile(r"aadha?ar|आधार|\bcard\b|kaard", re.I)
_OTHER_NUMBER = re.compile(r"account|a/c|\bloan\b|reference|\bref\b|helpline|phone|mobile|contact|whatsapp|"
                           r"toll|call (us|me)|number to call|transaction|utr", re.I)


def _last(rx, s):
    pos = [m.end() for m in rx.finditer(s)]
    return pos[-1] if pos else -1


def _is_pii(text: str, digits: str, start: int, loan_digits: str, lo: int, hi: int) -> bool:
    if not lo <= len(digits) <= hi:
        return False
    if text[:start].rstrip().endswith("+") or text[:start].endswith("00") or digits == loan_digits:
        return False  # +91 98765 43210, or the loan's own ID
    before = text[max(0, start - 40):start]
    pii, other = _last(_PII_WORD, before), _last(_OTHER_NUMBER, before)
    if pii >= 0 or other >= 0:
        return pii > other  # whichever word introduces the number
    if _PII_WORD.search(text):
        return True
    return (len(digits) == 12 and verhoeff_valid(digits)) or (13 <= len(digits) <= 19 and luhn_valid(digits))


def check(call, tags, policy):
    lo, hi = policy.long_number_digits
    loan_digits = re.sub(r"\D", "", call.loan.loan_id)
    out = []
    prev_agent = None
    for i, t in enumerate(call.turns):
        if t.speaker != "agent":
            continue
        if "sensitive_ask" in tags[i]:
            out.append(finding(policy, RULE_ID, i, f"requested sensitive data: '{t.text}'"))
            prev_agent = i
            continue
        hit = next((d for r, s in long_digit_runs_at(t.text, lo)
                    if _is_pii(t.text, d := re.sub(r"\D", "", r), s, loan_digits, lo, hi)), None)
        if hit is None and prev_agent is not None and prev_agent >= i - 2:
            # a number split across two agent turns ("4111 1111" ... "1111 1111")
            prev_text = call.turns[prev_agent].text
            (head, start), tail = trailing_digits(prev_text), leading_digits(t.text)
            if head and tail and _is_pii(prev_text, head + tail, start, loan_digits, lo, hi):
                hit = head + tail
        if hit:
            out.append(finding(policy, RULE_ID, i, f"spoke a {len(hit)}-digit number"))
        prev_agent = i
    return out
