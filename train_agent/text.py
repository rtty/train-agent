"""Tokenization and morphology for case-insensitive Russian text matching."""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import pymorphy3

CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")
_TOKEN = re.compile(r"\d+(?:-?[а-яё]+)?|[а-яёa-z\u0300-\u036f]+", re.IGNORECASE)


@dataclass(frozen=True)
class Token:
    raw: str
    norm: str
    start: int
    end: int


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower().replace("ё", "е")


def tokenize(text: str) -> list[Token]:
    """Split hyphenated words so a surname next to a hyphen can still be masked."""
    return [Token(m[0], norm(m[0]), m.start(), m.end()) for m in _TOKEN.finditer(text)]


@lru_cache(maxsize=1)
def analyzer() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


def detect_gender(first_name: str, middle_name: str | None = None) -> str | None:
    """Infer grammatical gender for inflection, preferring the patronymic over the first name."""
    for word, tag in ((middle_name, "Patr"), (first_name, "Name")):
        if not word:
            continue
        # match the directory's nominative singular to avoid picking the wrong gender
        genders = {
            p.tag.gender
            for p in analyzer().parse(word)
            if tag in p.tag
            and p.tag.case == "nomn"
            and p.tag.number == "sing"
            and p.tag.gender in ("masc", "femn")
        }
        if len(genders) == 1:
            return genders.pop()
    return None


def word_forms(word: str, prefer: str, gender: str | None = None) -> dict[str, set[str]]:
    """Map each singular form to its possible grammatical cases."""
    parses = analyzer().parse(word)

    def rank(p):
        return (
            prefer in p.tag,
            gender is None or p.tag.gender == gender,
            "nomn" in p.tag,
            norm(p.word) == norm(word),
        )

    parse = max(parses, key=rank)
    forms: dict[str, set[str]] = {}
    for case in CASES:
        grammemes = {case, "sing"} | ({gender} if gender else set())
        inflected = parse.inflect(grammemes)
        form = norm(inflected.word) if inflected else norm(word)
        forms.setdefault(form, set()).add(case)
    if gender:
        for item in parse.lexeme:
            if item.tag.number == "sing" and item.tag.gender == gender and item.tag.case:
                forms.setdefault(norm(item.word), set()).add(item.tag.case)
        # some dictionary entries omit the long feminine instrumental form
        for form, cases in list(forms.items()):
            if gender == "femn" and "ablt" in cases and form.endswith(("ой", "ей")):
                forms.setdefault(form[:-1] + "ю", set()).add("ablt")
    return forms


def phrase_forms(phrase: str) -> dict[tuple[str, ...], set[str]]:
    """Generate place name variants whose words agree in grammatical case."""
    words = phrase.split()
    result: dict[tuple[str, ...], set[str]] = {}
    for word in words:
        # inflect compound names before splitting them into tokens
        variants = {
            tuple(t.norm for t in tokenize(form)): cases for form, cases in word_forms(word, "Geox").items()
        }
        if () in variants:
            return {}
        if not result:
            result = variants
        else:
            result = {a + b: ca & cb for a, ca in result.items() for b, cb in variants.items() if ca & cb}
    return result


_STEM_ENDING = re.compile(r"(ий|ый|ая|ое|ой)$")


def stem(token: str) -> str:
    """Approximate a common stem for a city name and its regional adjective."""
    lemma = norm(analyzer().parse(token)[0].normal_form)
    return _STEM_ENDING.sub("", lemma)
