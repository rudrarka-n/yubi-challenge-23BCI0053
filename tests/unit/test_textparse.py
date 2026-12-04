from datetime import date

import pytest
from hypothesis import given, strategies as st

from callguard.textparse import (int_to_words, long_digit_runs, luhn_valid, spoken_amounts, spoken_dates,
                                 spoken_dates_at, verhoeff_valid, words_to_int)


@pytest.mark.parametrize("text,expected", [
    ("Your EMI of ₹12,500 is due", [12500]),
    ("Rs. 12500 pending", [12500]),
    ("INR 900 late fee", [900]),
    ("12,500 rupees outstanding", [12500]),
    ("twelve thousand five hundred rupees", [12500]),
    ("one lakh twenty thousand rupees", [120000]),
    ("no money mentioned here", []),
])
def test_spoken_amounts(text, expected):
    assert spoken_amounts(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("due on 5 January 2027", [date(2027, 1, 5)]),
    ("due on January 5, 2027", [date(2027, 1, 5)]),
    ("due on 05/01/2027", [date(2027, 1, 5)]),      # Indian dd/mm/yyyy
    ("pending since 5th march 2027", [date(2027, 3, 5)]),
    ("due on 31 February 2027", [date.min]),        # impossible date never matches a real due date
])
def test_spoken_dates(text, expected):
    assert spoken_dates(text) == expected


@given(st.integers(min_value=1, max_value=99_99_99_999))
def test_words_roundtrip(n):
    assert words_to_int(int_to_words(n)) == n


def test_long_digit_runs():
    assert long_digit_runs("card 4111 2222 3333 4444 linked", 12)
    assert long_digit_runs("aadhaar 1234-5678-9012", 12)
    assert not long_digit_runs("call 1800-209-4455 for help", 12)
    assert not long_digit_runs("loan LN00000042", 12)


@pytest.mark.parametrize("text,expected", [
    ("Rupees 13,000 is pending.", [13000]),
    ("That is 1.5 lakh rupees.", [150000]),
    ("2 lakh 50 thousand rupees", [250000]),
    ("Your EMI of ₹12 500 is due.", [12500]),
    ("Rs. 12,500.50 please.", [12500.5]),
    ("rupees twelve thousand five hundred", [12500]),
    ("seventeen thousand rupees 25/11/2026 ko due thi", [17000]),  # the date is not an amount
    ("13,500 INR is pending.", [13500]),
    ("Rs.  13500 is pending.", [13500]),                    # two spaces
    ("thirteen thousand five hundred is pending", [13500]),  # words, no currency word
    ("12 thousand 500 rupees", [12500]),
    ("Rs 25 thousand 750", [25750]),
    ("₹1 lakh 20 thousand", [120000]),
    ("call back in twenty minutes, a thousand thanks", []),
])
def test_amount_formats(text, expected):
    assert spoken_amounts(text) == expected


@pytest.mark.parametrize("text", ["due on 2027-01-05", "due on 5 JANUARY 2027", "due on 5th of January 2027"])
def test_date_formats(text):
    assert spoken_dates(text) == [date(2027, 1, 5)]


@pytest.mark.parametrize("text", ["due on 5 Jan 2027", "due on Jan. 5, 2027", "due on 5 January", "due on 5th Jan"])
def test_short_month_and_no_year_dates(text):
    assert [d for d, _ in spoken_dates_at(text, default_year=2027)] == [date(2027, 1, 5)]


def test_no_year_dates_need_a_default_year_and_may_is_not_a_month_alone():
    assert spoken_dates_at("due on 5 January") == []
    assert spoken_dates_at("you may 5 times ask", default_year=2027) == []


def test_digit_runs_with_dots_double_spaces_and_words():
    assert long_digit_runs("card 4111.1111.1111.1111", 12)
    assert long_digit_runs("card 4111  1111  1111  1111", 12)
    assert long_digit_runs("aadhaar nine eight seven six five four three two one zero one two", 12) == ["987654321012"]


def test_checksums():
    assert luhn_valid("4539578763621486") and not luhn_valid("4539578763621487")
    assert verhoeff_valid("234123412346") and not verhoeff_valid("234123412345")
