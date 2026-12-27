"""Index place names and match them against the message."""

import json
from dataclasses import dataclass
from pathlib import Path

from train_agent.resources import LANGUAGE, QUESTIONS
from train_agent.text import Token, analyzer, phrase_forms, stem, tokenize

# words like "город" and "область" alone cannot identify a place
_IGNORED_PLACE_WORDS = set(LANGUAGE["generic_geo"])
_ROUTE = LANGUAGE["route"]
_ENDPOINTS = set(_ROUTE["origin"]) | set(_ROUTE["destination"])


@dataclass(frozen=True)
class Mention:
    start: int  # token offsets, end exclusive
    end: int
    ids: tuple[str, ...]
    cases: frozenset[str]
    prep: str | None

    @property
    def role(self) -> str | None:
        if self.prep in _ROUTE["origin"]:
            return "origin"
        if self.prep in _ROUTE["via"]:
            return "via"
        # same preposition can mark a destination or the current location
        if self.prep in _ROUTE["destination"]:
            if self.prep in _ROUTE["locative"] and not self.cases.intersection({"accs", "nomn"}):
                return "location" if "loct" in self.cases else None
            return "destination"
        return None

    def can_be(self, slot: str) -> bool:
        return self.role in (None, slot)


class Places:
    def __init__(self, path: Path):
        self.items = {p["id"]: p for p in json.loads(path.read_text(encoding="utf-8"))}
        self.forms: dict[tuple[str, ...], dict[str, set[str]]] = {}
        self.names: dict[tuple[str, ...], set[str]] = {}
        for pid, place in self.items.items():
            for name in [place["name"], *place["aliases"]]:
                self.names.setdefault(tuple(t.norm for t in tokenize(name)), set()).add(pid)
                for form, cases in phrase_forms(name).items():
                    self.forms.setdefault(form, {}).setdefault(pid, set()).update(cases)

    def by_name(self, name: str) -> set[str]:
        return self.names.get(tuple(t.norm for t in tokenize(name)), set())

    def scan(self, tokens: list[Token], text: str) -> list[Mention]:
        """Prefer the longest match. Empty IDs indicate a place outside the catalog."""
        mentions: list[Mention] = []
        longest = max(map(len, self.forms))
        i = 0
        while i < len(tokens):
            prep = tokens[i - 1].norm if i else None
            if prep in LANGUAGE["city_qualifiers"] and i >= 2:
                prep = tokens[i - 2].norm
            if prep in LANGUAGE["alternatives"] and mentions and mentions[-1].end == i - 1:
                prep = mentions[-1].prep

            for size in range(min(longest, len(tokens) - i), 0, -1):
                found = self.forms.get(tuple(t.norm for t in tokens[i : i + size]))
                if found:
                    # compound names may contain spaces and hyphens, never sentence boundaries
                    if any(
                        text[tokens[j - 1].end : tokens[j].start].strip() not in ("", "-")
                        for j in range(i + 1, i + size)
                    ):
                        continue
                    ids = tuple(sorted(found))
                    if len(ids) > 1:
                        ids = self.narrow(ids, self._qualifier(tokens[i + size : i + size + 3]))
                    cases = frozenset().union(*(found[x] for x in ids))
                    mentions.append(Mention(i, i + size, ids, cases, prep))
                    i += size
                    break
            else:
                if prep in _ENDPOINTS:
                    forms = analyzer().parse(tokens[i].norm)
                    cases = frozenset(p.tag.case for p in forms if "Geox" in p.tag and p.tag.case)
                    if cases:
                        mentions.append(Mention(i, i + 1, (), cases, prep))
                i += 1
        return mentions

    def _qualifier(self, tail: list[Token]) -> list[Token]:
        # "в Курской области" qualifies the city, "в Ростов Великий" starts another endpoint
        for i, word in enumerate(tail):
            if (word.norm,) in self.forms or word.norm in _ROUTE["via"]:
                return tail[:i]
            if word.norm in _ENDPOINTS:
                if (
                    word.norm in _ROUTE["locative"]
                    and i + 1 < len(tail)
                    and any({"ADJF", "loct"} <= p.tag.grammemes for p in analyzer().parse(tail[i + 1].norm))
                ):
                    continue
                return tail[:i]
        return tail

    def _stems(self, pid: str) -> set[str]:
        place = self.items[pid]
        words = " ".join([place["name"], place["region"], *place["aliases"]])
        return {stem(t.norm) for t in tokenize(words) if t.norm not in _IGNORED_PLACE_WORDS}

    def narrow(self, ids: tuple[str, ...], tokens: list[Token]) -> tuple[str, ...]:
        """Select an option only if the reply uniquely identifies it. Otherwise keep all candidates."""
        if len(ids) < 2:
            return ids
        stems = {pid: self._stems(pid) for pid in ids}
        said = {stem(t.norm) for t in tokens if t.norm not in _IGNORED_PLACE_WORDS}
        # only count stems unique to one of the offered places
        hits = [pid for pid in ids if said & (stems[pid] - set().union(*(stems[o] for o in ids if o != pid)))]
        if len(hits) != 1:
            return ids
        # "Великий Новгород" shares an adjective with "Ростов Великий"
        for token in tokens:
            if stem(token.norm) not in stems[hits[0]] and any(
                "Geox" in p.tag for p in analyzer().parse(token.norm)
            ):
                return ids
        return (hits[0],)

    def label(self, pid: str) -> str:
        place = self.items[pid]
        return QUESTIONS["place"].format(**place)
