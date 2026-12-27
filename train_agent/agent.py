"""Coordinate one dialogue turn and delegate field decisions to the slots."""

from datetime import date
from functools import lru_cache
from pathlib import Path

from train_agent import prompt, slot_values
from train_agent.contracts import DialogueState, Model, Question, SearchRequest, Status, TurnResult
from train_agent.extraction import Reading, check, extract
from train_agent.places import Places
from train_agent.policy import next_question, search_request
from train_agent.privacy import Anonymizer
from train_agent.resources import ROOT
from train_agent.slot_values import Resolved, Unordered, Value
from train_agent.slots import SLOTS, Turn, require_direction, resolve_direction
from train_agent.text import tokenize

DATA = ROOT / "data"


class Agent:
    def __init__(self, data: Path = DATA):
        self.places = Places(data / "places.json")
        self.anonymizer = Anonymizer(data / "employees.json", self.places)

    def handle(self, text: str, state: DialogueState | None, today: date, model: Model) -> TurnResult:
        slots, asked = _restore(state or {}, today)
        turn = self.read(text, today, asked)
        if turn is None:
            return _result("rephrase", _state(slots, asked))

        replied, skip = _resolve_reply(turn, asked, slots)
        reading = extract(turn, asked, skip, model)
        if reading is None:
            if not replied:
                return _result("rephrase", _state(slots, asked))
            # the reply is already resolved; still apply what the code sees in the message
            reading = check(dict.fromkeys(prompt.FIELDS), turn, skip)

        _merge(slots, turn, reading, replied)
        require_direction(slots, turn, replied)
        return self._decide(slots)

    def read(self, text: str, today: date, asked: str | None = None) -> Turn | None:
        result = self.anonymizer.mask(text, city_expected=asked in ("origin", "destination"))
        if result is None:
            return None
        # keep names and label numbers out of city and date matching
        clean = result.clean
        tokens = tokenize(clean)
        return Turn(
            clean,
            result.masked,
            tokens,
            result.people,
            self.places.scan(tokens, clean),
            today,
            self.places,
            asked,
        )

    def _decide(self, slots: dict[str, Value]) -> TurnResult:
        if question := next_question(slots, self.places):
            return _result("question", _state(slots, question["slot"]), question=question)
        return _result("search", {}, search=search_request(slots))


def _restore(state: DialogueState, today: date) -> tuple[dict[str, Value], str | None]:
    slots = slot_values.load(state.get("slots", {}))
    day = slots.get("date")
    if isinstance(day, Resolved) and day.value < today.isoformat():
        del slots["date"]
    return slots, state.get("asked")


def _resolve_reply(
    turn: Turn, asked: str | None, slots: dict[str, Value]
) -> tuple[dict[str, Value], set[str]]:
    pair = slots.get("destination")
    if asked == "destination" and isinstance(pair, Unordered):
        if answer := resolve_direction(turn, pair):
            return answer, {"origin", "destination"}
    elif asked and asked in SLOTS:
        slot = SLOTS[asked]
        if value := slot.reply(turn, slots.get(asked)):
            return {asked: value}, set(slot.reply_fields or (asked,))
    return {}, set()


def _merge(slots: dict[str, Value], turn: Turn, reading: Reading, replied: dict[str, Value]) -> None:
    slots.update(reading.values)
    slots.update(replied)
    # local checks may supply a value even if the model got it wrong
    for name in reading.rejected - reading.values.keys():
        if SLOTS[name].is_stale(turn, slots):
            slots.pop(name, None)


def _state(slots: dict[str, Value], asked: str | None) -> DialogueState:
    if asked is None:
        return {}
    return {"slots": slot_values.dump(slots), "asked": asked}


def _result(
    status: Status,
    state: DialogueState,
    *,
    search: SearchRequest | None = None,
    question: Question | None = None,
) -> TurnResult:
    return {"status": status, "search": search, "question": question, "state": state}


@lru_cache(maxsize=1)
def default_agent() -> Agent:
    return Agent()


def handle_turn(text: str, state: DialogueState | None, today: date, model: Model) -> TurnResult:
    """Process one message. Pass the returned state into the next turn of the same dialogue."""
    return default_agent().handle(text, state, today, model)
