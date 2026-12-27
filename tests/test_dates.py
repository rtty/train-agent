from datetime import date

import pytest

from tests.helpers import TODAY
from train_agent import dates
from train_agent.text import tokenize


@pytest.mark.parametrize(
    "date_text, text, today, expected",
    [
        ("послезавтра", "послезавтра", TODAY, date(2026, 12, 26)),
        ("в четверг", "в четверг", TODAY, date(2026, 12, 31)),  # today is Thursday
        ("на 30-е", "на 30-е", TODAY, date(2026, 12, 30)),
        ("24-го", "24-го", TODAY, date(2027, 1, 24)),
        ("31-го", "на 31-е", date(2026, 2, 1), date(2026, 3, 31)),
        ("15 числа", "билет 15 числа", TODAY, date(2027, 1, 15)),
        ("пятницу", "в следующую пятницу", TODAY, None),
        ("15", "поезд 15 в 15:05", TODAY, None),
        ("7", "в 7 утра", TODAY, None),
        ("12", "12 января", TODAY, None),
        ("30", "на 30.01", TODAY, None),
        ("2", "через 2 дня", TODAY, None),
    ],
)
def test_dates(date_text, text, today, expected):
    assert dates.resolve(date_text, text, tokenize(text), today) == expected


def test_bare_day_accepted_when_date_expected():
    assert dates.resolve("12", "12", tokenize("12"), TODAY, date_expected=True) == date(2027, 1, 12)
