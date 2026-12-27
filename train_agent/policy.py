"""Choose the next question or build a search request from resolved slots."""

from train_agent.contracts import Question, SearchRequest
from train_agent.places import Places
from train_agent.resources import QUESTIONS
from train_agent.slot_values import Resolved, Value
from train_agent.slots import DATE, DESTINATION, ORIGIN, TIME, TRAVELLER, question


def next_question(slots: dict[str, Value], places: Places) -> Question | None:
    def different_cities():
        if slots["origin"] == slots["destination"]:
            return question("destination", QUESTIONS["same_city"])
        return None

    checks = (
        lambda: TRAVELLER.ask(slots.get("traveller"), places),
        lambda: DESTINATION.ask(slots.get("destination"), places),
        lambda: ORIGIN.ask(slots.get("origin"), places),
        different_cities,
        lambda: DATE.ask(slots.get("date"), places),
        lambda: TIME.ask(slots.get("time_of_day"), places),
    )
    return next((q for check in checks if (q := check())), None)


def _resolved(slots: dict[str, Value], name: str) -> str | None:
    value = slots.get(name)
    return value.value if isinstance(value, Resolved) else None


def search_request(slots: dict[str, Value]) -> SearchRequest:
    def required(name: str) -> str:
        value = _resolved(slots, name)
        if value is None:
            raise ValueError(f"Для поиска не хватает поля {name}")
        return value

    return {
        "origin_id": required("origin"),
        "destination_id": required("destination"),
        "date": required("date"),
        "time_of_day": _resolved(slots, "time_of_day") or None,
        "traveller": _resolved(slots, "traveller") or "self",
    }
