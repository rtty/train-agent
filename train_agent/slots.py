"""Each slot interprets short replies, checks proposed values, and asks for clarification."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from itertools import pairwise

from train_agent import dates
from train_agent.contracts import Question
from train_agent.places import Mention, Places
from train_agent.privacy import Person
from train_agent.resources import LANGUAGE, QUESTIONS
from train_agent.slot_values import Ambiguous, Resolved, Unknown, Unordered, Value
from train_agent.text import Token, analyzer, phrase_forms, tokenize

TIME_CASES = LANGUAGE["time_of_day"]
SELF_WORDS = set(LANGUAGE["self_words"])


@dataclass(frozen=True, slots=True)
class Grounding:
    """A local value can be valid even when the model proposed a different one."""

    value: Value | None = None
    accepted: bool = True


@dataclass(frozen=True)
class Turn:
    """Local evidence shared by both attempts within a turn."""

    text: str
    masked: str
    tokens: list[Token]
    people: list[Person]
    mentions: list[Mention]
    today: date
    places: Places
    asked: str | None = None

    @cached_property
    def date_hints(self) -> set[date | None]:
        return dates.hints(self.text, self.tokens, self.today, date_expected=self.asked == "date")

    @cached_property
    def times(self) -> tuple[str, ...]:
        found = {
            p.normal_form
            for i, token in enumerate(self.tokens)
            if not (i and self.tokens[i - 1].norm in ("добрый", "доброе", "доброй"))
            for p in analyzer().parse(token.norm)
            if "NOUN" in p.tag and p.tag.number == "sing" and p.tag.case in TIME_CASES.get(p.normal_form, ())
        }
        return tuple(time for time in TIME_CASES if time in found)

    @property
    def with_companion(self) -> bool:
        """ "Орлов и я": the author and someone else, which is two tickets."""
        pairs = {f"{a.norm} {b.norm}" for a, b in pairwise(self.tokens)}
        someone = bool(self.people) or self.third_party
        return someone and not pairs.isdisjoint(LANGUAGE["together"])

    @cached_property
    def third_party(self) -> bool:
        """Someone else is meant as the passenger, but no employee is named for that word."""
        words = [t.norm for t in self.tokens]
        in_city = {i for m in self.mentions for i in range(m.start, m.end)}
        sending = False
        for i, word in enumerate(words):
            sending = sending or word in LANGUAGE["send_verbs"]
            previous = words[i - 1] if i else ""
            # "пассажир" stands for a masked name; "коллеге Орлову" already names the person
            if word == "пассажир" or "пассажир" in words[max(0, i - 1) : i + 2] or i in in_city:
                continue
            if previous in LANGUAGE["visiting_prepositions"]:
                continue
            if word in LANGUAGE["other_pronouns"] and word not in ("его", "ее", "их"):
                return True
            marked = sending or previous in LANGUAGE["passenger_markers"]
            if marked and word in LANGUAGE["other_pronouns"]:
                return True
            for parse in analyzer().parse(word):
                if parse.score < 0.3 or not {"NOUN", "anim"} <= parse.tag.grammemes:
                    continue
                if {"Name", "Surn", "Geox"} & parse.tag.grammemes:
                    continue
                if parse.tag.case == "datv" or (marked and parse.tag.case in ("accs", "gent")):
                    return True
        return False

    @property
    def passengers(self) -> list[Person]:
        """Named people, ignoring doubtful words when a certain name is present."""
        people = [p for p in self.people if not p.visited_only]
        return [p for p in people if not p.doubtful or p.recipient] or people

    @property
    def explicit_self(self) -> bool:
        pairs = (f"{a.norm} {b.norm}" for a, b in pairwise(self.tokens))
        return any(pair in LANGUAGE["self_recipient"] for pair in pairs)

    @property
    def about_self(self) -> bool:
        return any(t.norm in SELF_WORDS for t in self.tokens)


def question(slot: str, text: str, options: Sequence[str] = ()) -> Question:
    return {"slot": slot, "text": text, "options": list(options)}


class Slot:
    name: str
    model_field: str
    reply_fields: tuple[str, ...] = ()

    def reply(self, turn: Turn, previous: Value | None) -> Value | None:
        return None

    def ground(self, raw: str | None, turn: Turn) -> Grounding:
        raise NotImplementedError

    def ask(self, value: Value | None, places: Places) -> Question | None:
        return None

    def is_stale(self, turn: Turn, slots: dict[str, Value]) -> bool:
        """Check whether new evidence invalidates a stored value after a rejected proposal."""
        return False


class City(Slot):
    # apply short city replies only to the requested endpoint
    reply_fields = ("origin", "destination")

    def __init__(self, name: str, prompt: str):
        self.name = self.model_field = name
        self.prompt = prompt

    @staticmethod
    def value_of(ids: Sequence[str]) -> Value:
        if not ids:
            return Unknown()
        return Resolved(ids[0]) if len(ids) == 1 else Ambiguous(tuple(ids))

    def reply(self, turn: Turn, previous: Value | None) -> Value | None:
        if isinstance(previous, Ambiguous) and any(t.norm == "не" for t in turn.tokens):
            return previous
        if len(turn.mentions) > 1:
            return None
        # a regional qualifier like "в Красноярске" can still narrow the offered cities
        if any(not m.can_be(self.name) and (m.ids or m.role != "location") for m in turn.mentions):
            return None
        options = previous.options if isinstance(previous, Ambiguous) else ()
        chosen = turn.places.narrow(options, turn.tokens) if options else ()
        if len(chosen) == 1:
            return Resolved(chosen[0])
        if turn.mentions:
            mention = turn.mentions[0]
            if not mention.can_be(self.name) or (not mention.ids and not mention.role):
                return None
            return self.value_of([i for i in mention.ids if i in options] or mention.ids)
        return None

    def ground(self, raw: str | None, turn: Turn) -> Grounding:
        explicit = [m for m in turn.mentions if m.role == self.name]
        if any(not m.ids for m in explicit):
            return Grounding(Unknown())
        if not raw:
            return Grounding(self._cities(explicit) if explicit else None)
        ids = turn.places.by_name(raw)
        if ids:
            candidates = explicit or [m for m in turn.mentions if m.role is None]
            supported = [m for m in candidates if ids.intersection(m.ids)]
            if not supported:
                return Grounding(accepted=False)
            # keep all explicit alternatives even if the model picked one
            return Grounding(self._cities(explicit or supported))
        # unknown cities still need to match the route direction in the message
        words = [t.norm for t in turn.tokens]
        for form, cases in phrase_forms(raw).items() if tokenize(raw) else ():
            for i in range(len(words) - len(form) + 1):
                prep = words[i - 1] if i else None
                mention = Mention(i, i, (), frozenset(cases), prep)
                if tuple(words[i : i + len(form)]) == form and (
                    mention.role == self.name
                    or (
                        mention.role is None
                        and not explicit
                        and (
                            turn.asked == self.name
                            or any("Geox" in p.tag for w in form for p in analyzer().parse(w))
                        )
                    )
                ):
                    return Grounding(Unknown())
        return Grounding(accepted=False)

    def _cities(self, mentions: list[Mention]) -> Value:
        return self.value_of(sorted({pid for m in mentions for pid in m.ids}))

    def ask(self, value: Value | None, places: Places) -> Question | None:
        if isinstance(value, Unordered):
            options = (*value.first, *value.second)
            variants = QUESTIONS["separator"].join(places.label(i) for i in options)
            return question(self.name, QUESTIONS["direction"].format(options=variants), options)
        if isinstance(value, Ambiguous):
            variants = QUESTIONS["separator"].join(places.label(i) for i in value.options)
            return question(self.name, QUESTIONS["ambiguous_city"].format(options=variants), value.options)
        if value is None:
            return question(self.name, self.prompt)
        if isinstance(value, Unknown):
            return question(self.name, QUESTIONS["unknown_city"].format(prompt=self.prompt))
        return None

    def is_stale(self, turn: Turn, slots: dict[str, Value]) -> bool:
        previous = slots.get(self.name)
        return any(m.can_be(self.name) and self.value_of(m.ids) != previous for m in turn.mentions)


def require_direction(slots: dict[str, Value], turn: Turn, replied: dict[str, Value]) -> None:
    """The model's choice of direction cannot be checked, so drop it and ask."""
    cities = [m for m in turn.mentions if m.ids]
    bare = len(cities) == 2 and len(turn.mentions) == 2 and all(m.role is None for m in cities)
    if bare and cities[0].ids != cities[1].ids and not {"origin", "destination"} & replied.keys():
        slots["destination"] = Unordered(cities[0].ids, cities[1].ids)
        slots.pop("origin", None)


def resolve_direction(turn: Turn, pair: Unordered) -> dict[str, Value]:
    """ "в Казань" picks the destination, "из Москвы" picks the origin; the other city follows."""
    if len(turn.mentions) > 1:
        return {}
    offered = (*pair.first, *pair.second)
    if turn.mentions:
        chosen = tuple(i for i in turn.mentions[0].ids if i in offered)
    else:
        chosen = turn.places.narrow(offered, turn.tokens)
    group = next((g for g in (pair.first, pair.second) if chosen and set(chosen) <= set(g)), None)
    if group is None:
        return {}
    other = pair.second if group == pair.first else pair.first
    named, rest = City.value_of(chosen), City.value_of(other)
    if turn.mentions and turn.mentions[0].role == "origin":
        return {"origin": named, "destination": rest}
    return {"origin": rest, "destination": named}


class Date(Slot):
    name, model_field = "date", "date_text"

    def reply(self, turn: Turn, previous: Value | None) -> Value | None:
        if len(turn.date_hints) == 1:
            day = next(iter(turn.date_hints))
            return Resolved(day.isoformat()) if day else Unknown()
        return None

    def ground(self, raw: str | None, turn: Turn) -> Grounding:
        if raw and not dates.find(raw, turn.tokens, date_expected=turn.asked == "date"):
            return Grounding(accepted=False)
        if turn.date_hints:
            if len(turn.date_hints) > 1:
                return Grounding(Ambiguous(()))
            day = next(iter(turn.date_hints))
        elif raw:
            day = dates.resolve(raw, turn.text, turn.tokens, turn.today)
        else:
            return Grounding()
        return Grounding(Resolved(day.isoformat()) if day else Unknown())

    def is_stale(self, turn: Turn, slots: dict[str, Value]) -> bool:
        return bool(turn.date_hints)

    def ask(self, value: Value | None, places: Places) -> Question | None:
        if value is None or isinstance(value, Ambiguous):
            return question(self.name, QUESTIONS["date"])
        if isinstance(value, Unknown):
            return question(self.name, QUESTIONS["unknown_date"])
        return None


class TimeOfDay(Slot):
    name = model_field = "time_of_day"

    def reply(self, turn: Turn, previous: Value | None) -> Value | None:
        if isinstance(previous, Ambiguous) and not turn.times:
            phrase = f" {' '.join(t.norm for t in turn.tokens)} "
            if any(f" {opt} " in phrase for opt in LANGUAGE["any_time"]):
                return Resolved("")
        return None

    def ground(self, raw: str | None, turn: Turn) -> Grounding:
        accepted = raw is None or raw in turn.times
        if len(turn.times) > 1:
            return Grounding(Ambiguous(turn.times), accepted=accepted)
        if turn.times:
            return Grounding(Resolved(turn.times[0]), accepted=accepted)
        return Grounding(accepted=accepted)

    def ask(self, value: Value | None, places: Places) -> Question | None:
        if isinstance(value, Ambiguous):
            return question(self.name, QUESTIONS["time_of_day"], value.options)
        return None


class Traveller(Slot):
    name = model_field = "traveller"

    def reply(self, turn: Turn, previous: Value | None) -> Value | None:
        people = turn.passengers
        if turn.with_companion or (turn.third_party and not turn.explicit_self):
            return None
        if len(people) == 1 and len(people[0].ids) == 1:
            return Resolved(people[0].ids[0])
        if not people and turn.about_self:
            return Resolved("self")
        return None

    def ground(self, raw: str | None, turn: Turn) -> Grounding:
        # the person booking the trip may name a different passenger
        if turn.with_companion or (turn.third_party and not turn.explicit_self):
            return Grounding(Unknown())  # never default to the author
        recipients = [p for p in turn.passengers if p.recipient]
        candidates = recipients or turn.passengers
        if not candidates:
            if turn.explicit_self and turn.people:
                return Grounding(Resolved("self"))
            if raw not in (None, "self"):
                return Grounding(Unknown(), accepted=False)
            # incidental first-person phrases like "я думаю" must not change a saved passenger
            return Grounding(Resolved("self") if turn.explicit_self else None)
        if len(candidates) > 1:
            ids = tuple(sorted({i for p in candidates for i in p.ids}))
            accepted = raw in (None, "self") or raw in {p.label for p in candidates}
            return Grounding(Ambiguous(ids), accepted=accepted)
        person = candidates[0]
        if not person.ids:
            return Grounding(Unknown())
        if raw == person.label and len(person.ids) == 1:
            return Grounding(Resolved(person.ids[0]))
        if not recipients and raw == "self" and turn.about_self:
            return Grounding(Resolved("self"))
        return Grounding(Ambiguous(person.ids), accepted=raw == person.label)

    def ask(self, value: Value | None, places: Places) -> Question | None:
        if isinstance(value, Unknown):
            return question(self.name, QUESTIONS["unknown_traveller"])
        if isinstance(value, Ambiguous):
            text = QUESTIONS["traveller"]
            return question(self.name, text, value.options)
        return None


ORIGIN = City("origin", QUESTIONS["origin"])
DESTINATION = City("destination", QUESTIONS["destination"])
DATE, TIME, TRAVELLER = Date(), TimeOfDay(), Traveller()

SLOTS = {s.name: s for s in (ORIGIN, DESTINATION, DATE, TIME, TRAVELLER)}
