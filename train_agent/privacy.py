"""Mask names before calling the model. A word that may be a surname is masked too."""

import json
import re
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from train_agent.places import Mention, Places
from train_agent.resources import LANGUAGE
from train_agent.text import CASES, Token, analyzer, detect_gender, norm, tokenize, word_forms

_INITIALS_BEFORE = re.compile(r"(?:\b[А-ЯЁ]\.\s*){1,2}$", re.I)
_INITIALS_AFTER = re.compile(r"(?:\s*[А-ЯЁ]\.){1,2}", re.I)
_USER_LABEL = re.compile(r"\[человек_\d+\]", re.I)
_CITY_PREPS = {word: set(cases) for word, cases in LANGUAGE["city_cases"].items()}
_CITY_PREPS.update({word: set(CASES) for word in LANGUAGE["city_qualifiers"]})


class Decision(Enum):
    PERSON = auto()
    KEEP = auto()
    AMBIGUOUS = auto()


@dataclass(slots=True)
class Person:
    label: str
    ids: tuple[str, ...]  # empty for people outside the employee directory
    recipient: bool = False
    visited_only: bool = True
    doubtful: bool = False  # surname or city: masked, and the user is asked


@dataclass(frozen=True, slots=True)
class MaskedText:
    masked: str
    people: list[Person]

    @property
    def clean(self) -> str:
        return _USER_LABEL.sub("пассажир", self.masked)


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    person: Person


@dataclass(slots=True)
class _Part:
    index: int
    ids: set[str]
    kinds: set[str]
    cases: set[str]


class Anonymizer:
    def __init__(self, path: Path, places: Places):
        self.places = places
        self.forms: dict[str, list[tuple[str, str, set[str]]]] = {}
        self.initials: dict[str, str] = {}
        for e in json.loads(path.read_text(encoding="utf-8")):
            self.initials[e["id"]] = norm(e["first_name"][:1] + (e.get("middle_name") or "")[:1])
            gender = detect_gender(e["first_name"], e.get("middle_name"))
            for kind, tag in (("last_name", "Surn"), ("first_name", "Name"), ("middle_name", "Patr")):
                if kind == "middle_name" and not e.get(kind):
                    continue
                for form, cases in word_forms(e[kind], tag, gender).items():
                    self.forms.setdefault(form, []).append((e["id"], kind, cases))

    def _is_city(self, tokens: list[Token], i: int, city_expected: bool) -> bool:
        key = (tokens[i].norm,)
        if city_expected and len(tokens) == 1 and key in self.places.names:
            return True
        if key not in self.places.forms or not i:
            return False
        city_cases = set().union(*self.places.forms[key].values())
        return bool(_CITY_PREPS.get(tokens[i - 1].norm, set()) & city_cases)

    def _unknown_name(self, tokens: list[Token], i: int) -> set[str] | None:
        """Return possible cases for a name missing from the employee directory."""
        token = tokens[i]
        if i and tokens[i - 1].norm in _CITY_PREPS:
            return None
        parses = analyzer().parse(token.norm)
        if "PREP" in parses[0].tag:
            return None
        name_tags = {"Surn", "Name", "Patr"}
        if re.fullmatch(r"[a-z]{2,}", token.norm):
            return set(CASES)  # "Orlov": transliterated names cannot be checked
        # "Вера", "Надежду": a first name that is also an ordinary word
        if (
            token.raw[0].isupper()
            and not any("Geox" in p.tag for p in parses)
            and any(p.is_known and "Name" in p.tag and p.score >= 0.1 for p in parses)
        ):
            return {p.tag.case for p in parses if "Name" in p.tag and p.tag.case}
        if not any("Geox" in p.tag for p in parses):
            # "отправьте Петровых": plural surnames, and surnames that look like adjectives
            after_send = i and tokens[i - 1].norm in LANGUAGE["send_verbs"] and token.raw[0].isupper()
            if after_send or {"Surn", "plur"} <= parses[0].tag.grammemes:
                return {p.tag.case for p in parses if p.tag.case}
        cases = {
            p.tag.case
            for p in parses
            if name_tags & p.tag.grammemes and p.tag.number == "sing" and p.tag.case
        }
        # common nouns and place names can outrank the recipient's name
        if "datv" in cases or (i and tokens[i - 1].norm in LANGUAGE["recipient"] and "gent" in cases):
            return cases
        if token.raw[0].isupper() and name_tags & parses[0].tag.grammemes:
            return cases or None
        return None

    def mask(self, text: str, *, city_expected: bool = False) -> MaskedText | None:
        # reject labels that could clash with generated ones
        if _USER_LABEL.search(text):
            return None
        tokens = tokenize(text)
        cities = self.places.scan(tokens, text)
        parts = self._find_parts(tokens, cities)
        groups = self._group_parts(text, tokens, parts)
        spans = self._resolve_people(text, tokens, groups, cities, city_expected)
        people = {span.person.label: span.person for span in spans}
        return MaskedText(self._replace_spans(text, spans), list(people.values()))

    def _find_parts(self, tokens: list[Token], cities: list[Mention]) -> list[_Part]:
        in_place = {i for m in cities if m.end - m.start > 1 for i in range(m.start, m.end)}
        parts: list[_Part] = []
        for i, token in enumerate(tokens):
            found = self.forms.get(token.norm)
            # a full name can overlap a place, as in "Анна Ростова на Дону"
            if i in in_place and not (
                found
                and parts
                and parts[-1].index == i - 1
                and any(eid in parts[-1].ids for eid, _, _ in found)
            ):
                continue
            if found:
                cases = set().union(*(c for _, _, c in found))
                parts.append(_Part(i, {e for e, _, _ in found}, {k for _, k, _ in found}, cases))
            elif (token.norm,) in self.places.forms:
                # check for surnames missing from the directory even if the city ranks first
                cases = {p.tag.case for p in analyzer().parse(token.norm) if "Surn" in p.tag and p.tag.case}
                if cases:
                    parts.append(_Part(i, set(), {"last_name"}, cases))
            elif (cases := self._unknown_name(tokens, i)) is not None:
                parts.append(_Part(i, set(), {"unknown"}, cases))

        return parts

    @staticmethod
    def _group_parts(text: str, tokens: list[Token], parts: list[_Part]) -> list[list[_Part]]:
        groups: list[list[_Part]] = []
        for part in parts:
            prev = groups[-1][-1] if groups else None
            if (
                prev
                and part.index == prev.index + 1
                and text[tokens[prev.index].end : tokens[part.index].start].isspace()
                and prev.cases & part.cases
                and (prev.ids & part.ids or not (prev.ids or part.ids))
                and not prev.kinds & part.kinds - {"unknown"}
            ):
                groups[-1].append(part)
            else:
                groups.append([part])

        return groups

    def _decide(
        self, group: list[_Part], tokens: list[Token], destinations: set[int], city_expected: bool
    ) -> Decision:
        if len(group) > 1:
            return Decision.PERSON
        i = group[0].index
        if i in destinations or self._is_city(tokens, i, city_expected):
            return Decision.KEEP
        if (tokens[i].norm,) not in self.places.forms:
            return Decision.PERSON
        prep = tokens[i - 1].norm if i else None
        if prep in LANGUAGE["ambiguous_prepositions"]:
            return Decision.AMBIGUOUS
        if prep in LANGUAGE["recipient"] or "datv" in group[0].cases:
            return Decision.PERSON
        # ask before sending a possible surname to the model
        return Decision.AMBIGUOUS

    def _resolve_people(
        self,
        text: str,
        tokens: list[Token],
        groups: list[list[_Part]],
        cities: list[Mention],
        city_expected: bool,
    ) -> list[_Span]:
        # two destinations can share one preposition
        destinations = {m.start for m in cities if m.ids and m.role == "destination" and "accs" in m.cases}
        people: dict[object, Person] = {}
        spans: list[_Span] = []
        for group in groups:
            index = group[0].index
            start, end = tokens[index].start, tokens[group[-1].index].end
            # attach initials between surnames to the first surname only
            boundary = spans[-1].end if spans else 0
            before = _INITIALS_BEFORE.search(text, boundary, start)
            after = _INITIALS_AFTER.match(text, end)
            # dotted initials can look like city abbreviations, e.g. "г."
            if before and before[0].count(".") == 1 and tokens[index - 1].norm in LANGUAGE["city_qualifiers"]:
                before = None
            decision = Decision.PERSON if before else self._decide(group, tokens, destinations, city_expected)
            doubtful = decision is Decision.AMBIGUOUS and not after
            if decision is Decision.KEEP:
                # initials may belong to the next surname, as in "из Пушкина П.И. Орлову"
                if after:
                    following = tokens[group[-1].index + 1 + after[0].count(".") :]
                    if not following or following[0].norm not in self.forms:
                        doubtful = True
                if not doubtful:
                    continue
            ids = set() if doubtful else set.intersection(*(p.ids for p in group))
            letters = "".join(t.norm for t in tokenize(initials[0])) if (initials := before or after) else ""
            if letters:
                ids = {eid for eid in ids if self.initials[eid].startswith(letters)}
            # reuse labels by employee ID across cases, falling back to spelling for unknown names
            key = frozenset(ids) or (tuple(tokens[p.index].norm for p in group), letters)
            label = f"[ЧЕЛОВЕК_{len(people) + 1}]"
            person = people.setdefault(key, Person(label, tuple(sorted(ids)), doubtful=doubtful))
            if before:
                start = before.start()
                index -= before[0].count(".")
            if after:
                end = after.end()
            cases = set.intersection(*(p.cases for p in group))
            prep = tokens[index - 1].norm if index else ""
            visiting = prep in ("к", "ко")
            person.visited_only &= visiting
            joined = spans and text[boundary:start].strip().lower() in ("и", *LANGUAGE["alternatives"])
            direct = prep in LANGUAGE["recipient"] or ("datv" in cases and not visiting)
            if direct or (joined and spans[-1].person.recipient):
                person.recipient = True
            spans.append(_Span(start, end, person))
        return spans

    @staticmethod
    def _replace_spans(text: str, spans: list[_Span]) -> str:
        pieces = []
        offset = 0
        for span in spans:
            pieces.extend((text[offset : span.start], span.person.label))
            offset = span.end
        pieces.append(text[offset:])
        return "".join(pieces)
