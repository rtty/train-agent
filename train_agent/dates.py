"""Resolve dates locally and return None for unsupported expressions."""

import re
from datetime import date, timedelta

from train_agent.resources import LANGUAGE
from train_agent.text import Token, analyzer, tokenize

RELATIVE: dict[str, int] = LANGUAGE["relative_days"]
WEEKDAYS: list[str] = LANGUAGE["weekdays"]
MONTHS = set(LANGUAGE["months"])
UNSUPPORTED_MODIFIERS = set(LANGUAGE["unsupported_modifiers"])
_FILLERS = set(LANGUAGE["date_fillers"])
_DAY = re.compile(r"(\d{1,2})(-?(?:е|го|ое|ого|му|ому))?")
_CLOCK = re.compile(r"(?<!\d)\d{1,2}\s*:\s*\d{2}(?!\d)")


def _calendar_word(word: str) -> str | None:
    for p in analyzer().parse(word):
        if {"NOUN", "inan"} <= p.tag.grammemes and (p.normal_form in MONTHS or p.normal_form in WEEKDAYS):
            return p.normal_form
    return None


def _numeric_day(tokens: list[Token], index: int, date_expected: bool) -> bool:
    # require date evidence in the message even if the model added an ordinal suffix
    match = _DAY.fullmatch(tokens[index].norm)
    if not match:
        return False
    if match[2] or (date_expected and len(tokens) == 1):
        return True
    return index + 1 < len(tokens) and tokens[index + 1].norm in ("числа", "число")


def _key(token: str) -> str:
    match = _DAY.fullmatch(token)
    return match[1] if match else token


def find(date_text: str, tokens: list[Token], *, date_expected: bool = False) -> tuple[int, int] | None:
    """Find the date phrase in the message, ignoring differences in prepositions."""
    needle = [_key(t.norm) for t in tokenize(date_text) if t.norm not in _FILLERS]
    hay = [(i, _key(t.norm)) for i, t in enumerate(tokens) if t.norm not in _FILLERS]
    for i in range(len(hay) - len(needle) + 1):
        part = hay[i : i + len(needle)]
        if needle and [word for _, word in part] == needle:
            start = part[0][0]
            if len(needle) == 1 and needle[0].isdecimal() and not _numeric_day(tokens, start, date_expected):
                continue
            return start, part[-1][0] + 1
    return None


def resolve(
    date_text: str, message: str, tokens: list[Token], today: date, *, date_expected: bool = False
) -> date | None:
    # ignore clock times so 15:05 cannot supply the day of the month
    clocks = list(_CLOCK.finditer(message))
    if clocks:
        tokens = [t for t in tokens if not any(m.start() <= t.start < m.end() for m in clocks)]
    span = find(date_text, tokens, date_expected=date_expected)
    if not span:
        return None
    start, _ = span
    around = [t.norm for t in tokens[max(0, start - 2) : start]]
    if (around and around[-1] in LANGUAGE["relative_prepositions"]) or any(
        "ADJF" in p.tag and p.normal_form in UNSUPPORTED_MODIFIERS
        for w in around
        for p in analyzer().parse(w)
    ):
        return None
    if any(_calendar_word(t.norm) in MONTHS for t in tokens):
        return None

    words = [t.norm for t in tokenize(date_text) if t.norm not in _FILLERS]
    if len(words) != 1:
        return None
    word = words[0]
    if word in RELATIVE:
        return today + timedelta(days=RELATIVE[word])

    lemma = _calendar_word(word)
    if lemma in WEEKDAYS:
        ahead = (WEEKDAYS.index(lemma) - today.weekday()) % 7
        return today + timedelta(days=ahead or 7)

    match = _DAY.fullmatch(word)
    if not match or not 1 <= int(match[1]) <= 31:
        return None
    if re.search(rf"(?<!\d){match[1]}[./]\d|\d[./]{match[1]}(?!\d)", message):
        return None  # numeric dates with a month need a separate parser
    day = today + timedelta(days=1)
    while day.day != int(match[1]):  # skip months without this day
        day += timedelta(days=1)
    return day


def hints(message: str, tokens: list[Token], today: date, *, date_expected: bool = False) -> set[date | None]:
    """Collect explicit date alternatives, including those the model omitted."""
    result = set()
    for i, t in enumerate(tokens):
        lemma = _calendar_word(t.norm)
        if lemma in MONTHS:
            return {None}
        if t.norm in RELATIVE or _numeric_day(tokens, i, date_expected) or lemma in WEEKDAYS:
            result.add(resolve(t.norm, message, tokens, today, date_expected=date_expected))
    return result
