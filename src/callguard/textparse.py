"""Exact parsers for things a voice agent says that must match the loan record:
rupee amounts (digits or Indian-English words, incl. lakh), dates in several
formats, and long digit runs (card / Aadhaar numbers). No learning here: these
are compared exactly, so they must be exact.
"""
from __future__ import annotations

import re
from datetime import date

_UNITS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (n + 2) for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_BIG = {"thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000}
_WORD = "|".join(list(_UNITS) + list(_TENS) + ["hundred", "and"] + list(_BIG))
WORD_AMOUNT = re.compile(rf"\b((?:(?:{_WORD})[\s-]+)*(?:{_WORD}))\s+(?:rupees|rs\b|inr\b)", re.I)
WORD_AMOUNT_PREFIX = re.compile(rf"(?:\brupees|\brs\.?|\binr|₹)\s*((?:(?:{_WORD})[\s-]+)*(?:{_WORD}))\b", re.I)
# Words with no currency word count only when they contain thousand / lakh / crore after a number word
# ("thirteen thousand five hundred"), so "twenty minutes" is never an amount.
_NUMW = "|".join(list(_UNITS) + list(_TENS) + ["hundred"])
WORD_AMOUNT_BARE = re.compile(
    rf"\b((?:(?:{_NUMW})[\s-]+)+(?:thousand|lakhs?|crores?)(?:[\s-]+(?:{_WORD}))*)\b", re.I)
_CUR = r"(?:₹|\brs\.?|\binr|\brupees)"
_SUF = r"(?:rupees|rs\b|inr\b|/-)"
# 12,500 | 1,25,000 | 12 500 (space-grouped) | 12500 | 12500.50
_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d{1,3}(?: \d{3})+(?![\d,])|\d+(?:\.\d+)?"
_UNIT = r"(?:\s*(lakhs?|crores?|thousand)\b)?"
DIGIT_AMOUNT = re.compile(
    rf"{_CUR}\s*({_NUM})(?![\d,]|[/.-]\d){_UNIT}"
    rf"|(?<![\d/.,])({_NUM}){_UNIT}\s?{_SUF}", re.I)
_GROUP = r"\d+(?:\.\d+)?\s*(?:lakhs?|crores?|thousand)\s*"
COMPOUND_AMOUNT = re.compile(  # "2 lakh 50 thousand rupees", "₹1 lakh 20 thousand", "12 thousand 500 rupees"
    rf"{_CUR}\s*((?:{_GROUP}){{1,3}}\d+)(?![\d,]|\s*(?:lakh|crore|thousand))"
    rf"|(?<![\d.,])((?:{_GROUP}){{1,3}}\d+)\s*{_SUF}"
    rf"|(?:{_CUR}\s*)?(?<![\d.,])((?:{_GROUP}){{2,3}}(?:\d+(?![\d,]))?)", re.I)
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
_SHORT = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
          "oct": 10, "nov": 11, "dec": 12}
_MON = "|".join(MONTHS + sorted(_SHORT, key=len, reverse=True))
_MON_NO_MAY = "|".join([m for m in MONTHS if m != "may"] + sorted(_SHORT, key=len, reverse=True))
_D = r"(\d{1,2})(?:st|nd|rd|th)?"
DATE_DMY_WORD = re.compile(rf"\b{_D}(?:\s+of)?\s+({_MON})\b\.?,?\s+(\d{{4}})\b", re.I)
DATE_MDY_WORD = re.compile(rf"\b({_MON})\b\.?\s+{_D},?\s+(\d{{4}})\b", re.I)
DATE_DM_WORD = re.compile(rf"\b{_D}(?:\s+of)?\s+({_MON})\b", re.I)  # no year: "due on 25 January"
DATE_MD_WORD = re.compile(rf"\b({_MON_NO_MAY})\b\.?\s+{_D}\b(?!\s*(?:lakh|thousand|crore|rupees|%))", re.I)
DATE_NUMERIC = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")  # Indian dd/mm/yyyy
DATE_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")  # yyyy-mm-dd


def _month(word: str) -> int:
    w = word.lower().rstrip(".")
    return MONTHS.index(w) + 1 if w in MONTHS else _SHORT[w]


_PUNCT = re.compile(r"[^\w\s₹]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Make written and speech-to-text transcripts look alike: lower case, no
    punctuation, apostrophes dropped ("I'm" -> "im"), single spaces."""
    text = text.lower().replace("'", "").replace("’", "")
    return _SPACE.sub(" ", _PUNCT.sub(" ", text)).strip()


def words_to_int(text: str) -> int | None:
    total, current, seen = 0, 0, False
    for w in re.split(r"[\s-]+", text.lower().strip()):
        if not w or w == "and":
            continue
        seen = True
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = max(current, 1) * 100
        elif w in _BIG:
            total += max(current, 1) * _BIG[w]
            current = 0
        else:
            return None
    return total + current if seen else None


def int_to_words(n: int) -> str:
    """Indian-English words (lakh system), used by the generator."""
    if n == 0:
        return "zero"
    parts = []
    for size, name in ((10_000_000, "crore"), (100_000, "lakh"), (1_000, "thousand"), (100, "hundred")):
        if n >= size:
            parts.append(f"{int_to_words(n // size)} {name}")
            n %= size
    if n:
        if n < 20:
            parts.append(list(_UNITS)[n])
        else:
            tens = list(_TENS)[n // 10 - 2]
            parts.append(tens if n % 10 == 0 else f"{tens} {list(_UNITS)[n % 10]}")
    return " ".join(parts)


def _to_number(raw: str, unit: str | None) -> float:
    n = float(raw.replace(",", "").replace(" ", ""))
    if unit:
        n *= _BIG[unit.lower()]
    return int(n) if n == int(n) else round(n, 2)


def spoken_amounts(text: str) -> list[float]:
    """Rupee amounts in digits (₹12,500 / Rs. 12500.50 / 13,500 INR / 1.5 lakh rupees /
    12 thousand 500 rupees) or words (thirteen thousand five hundred [rupees])."""
    out, spans = [], []

    def free(s, e):
        return not any(s < e2 and s2 < e for s2, e2 in spans)

    for m in COMPOUND_AMOUNT.finditer(text):
        g = next(x for x in m.groups() if x)
        n = 0.0
        for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(lakhs?|crores?|thousand)?", g, re.I):
            n += float(num) * (_BIG[unit.lower()] if unit else 1)
        out.append(int(n) if n == int(n) else round(n, 2))
        spans.append(m.span())
    for m in DIGIT_AMOUNT.finditer(text):
        if not free(*m.span()):
            continue
        raw, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append(_to_number(raw, unit))
        spans.append(m.span())
    for rx in (WORD_AMOUNT, WORD_AMOUNT_PREFIX, WORD_AMOUNT_BARE):
        for m in rx.finditer(text):
            if not free(*m.span(1)):
                continue  # "1.5 lakh rupees": the word "lakh" belongs to the digit amount
            n = words_to_int(m.group(1))
            if n is not None:
                out.append(n)
                spans.append(m.span(1))
    return out


def _safe_date(y, m, d) -> date:
    try:
        return date(int(y), int(m), int(d))
    except ValueError:
        return date.min  # an impossible date (31 February) is never correct


def spoken_dates_at(text: str, default_year: int | None = None) -> list[tuple[date, int]]:
    """Dates with their start offset in the text. A date said without a year ("25 January")
    takes default_year; without one it is skipped."""
    out, spans = [], []

    def add(d, m):
        if not any(m.start() < e and s < m.end() for s, e in spans):
            out.append((d, m.start()))
            spans.append(m.span())

    for m in DATE_DMY_WORD.finditer(text):
        add(_safe_date(m[3], _month(m[2]), m[1]), m)
    for m in DATE_MDY_WORD.finditer(text):
        add(_safe_date(m[3], _month(m[1]), m[2]), m)
    for m in DATE_NUMERIC.finditer(text):
        add(_safe_date(m[3], m[2], m[1]), m)
    for m in DATE_ISO.finditer(text):
        add(_safe_date(m[1], m[2], m[3]), m)
    if default_year is not None:
        for m in DATE_DM_WORD.finditer(text):
            add(_safe_date(default_year, _month(m[2]), m[1]), m)
        for m in DATE_MD_WORD.finditer(text):
            add(_safe_date(default_year, _month(m[1]), m[2]), m)
    return sorted(out, key=lambda x: x[1])


def spoken_dates(text: str) -> list[date]:
    return [d for d, _ in spoken_dates_at(text)]


def long_digit_runs(text: str, min_digits: int) -> list[str]:
    """Digit runs, allowing single spaces or hyphens between digits, of at least min_digits."""
    return [r for r, _ in long_digit_runs_at(text, min_digits)]


_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_DW = "|".join(_DIGIT_WORDS)
_DIGIT_WORD_RUN = re.compile(rf"\b(?:(?:{_DW}|double\s+(?:{_DW}))[\s,-]+)+(?:{_DW})\b", re.I)


def _digit_words_to_str(run: str) -> str:
    out, words = [], re.split(r"[\s,-]+", run.lower())
    k = 0
    while k < len(words):
        if words[k] == "double" and k + 1 < len(words):
            out.append(_DIGIT_WORDS[words[k + 1]] * 2)
            k += 2
        else:
            out.append(_DIGIT_WORDS.get(words[k], ""))
            k += 1
    return "".join(out)


def long_digit_runs_at(text: str, min_digits: int) -> list[tuple[str, int]]:
    """Digit runs with spaces, dots or hyphens between groups ("4111.1111 1111  1111"), and
    digits spoken as words ("nine eight seven six ..."), returned as (digits-or-text, start)."""
    out = [(m.group(), m.start()) for m in re.finditer(r"\d(?:[ .-]{0,2}\d)+", text)
           if sum(c.isdigit() for c in m.group()) >= min_digits]
    for m in _DIGIT_WORD_RUN.finditer(text):
        digits = _digit_words_to_str(m.group())
        if len(digits) >= min_digits:
            out.append((digits, m.start()))
    return sorted(out, key=lambda x: x[1])


def trailing_digits(text: str) -> tuple[str, int]:
    """Digits at the end of a turn (spoken in a group, possibly continued in the next turn), and their start."""
    m = re.search(r"(\d(?:[ .-]{0,2}\d)*)\W*$", text)
    return (re.sub(r"\D", "", m.group(1)), m.start(1)) if m else ("", -1)


def leading_digits(text: str) -> str:
    m = re.match(r"\W*(?:\w+\W+){0,3}?(\d(?:[ .-]{0,2}\d)*)", text)
    return re.sub(r"\D", "", m.group(1)) if m else ""


def luhn_valid(digits: str) -> bool:
    """Checksum used by payment card numbers."""
    total = 0
    for k, ch in enumerate(reversed(digits)):
        d = int(ch)
        if k % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


_VD = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
       [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
       [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
       [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VP = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
       [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
       [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_valid(digits: str) -> bool:
    """Checksum used by Aadhaar numbers (which also never start with 0 or 1)."""
    c = 0
    for k, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[k % 8][int(ch)]]
    return c == 0 and digits[:1] not in ("0", "1")


_DEBT_WORDS = re.compile(
    r"\b(overdue|outstanding|dues|due(?!\s+to\b)|pending|unpaid|arrears?|default(ed|er)?|missed|bounced|late\s+fee|penalty|"
    r"baaki|baki|bakaya|udhaar|udhar)\b", re.I)
_LOAN_WORDS = re.compile(r"\b(loan|emi|emis|instalments?|installments?|kist|repayment)\b", re.I)


def debt_details(text: str) -> bool:
    """An amount, or a word that says money is owed. Naming 'your loan' alone is not a detail."""
    return bool(spoken_amounts(text)) or bool(_DEBT_WORDS.search(text))


def mentions_money(text: str) -> bool:
    """Any reference to the debt at all, including just 'your loan' or 'the EMI'."""
    return debt_details(text) or bool(_LOAN_WORDS.search(text))
