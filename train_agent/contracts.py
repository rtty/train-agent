"""Public contracts for a single turn and its JSON-serializable state."""

from typing import Literal, Protocol, Required, TypedDict


class Model(Protocol):
    def complete(self, text: str) -> str: ...


class Question(TypedDict):
    slot: str
    text: str
    options: list[str]


class SearchRequest(TypedDict):
    origin_id: str
    destination_id: str
    date: str
    time_of_day: str | None
    traveller: str


class StoredValue(TypedDict, total=False):
    kind: Required[Literal["Resolved", "Ambiguous", "Unknown", "Unordered"]]
    value: str
    options: list[str]
    first: list[str]
    second: list[str]


class DialogueState(TypedDict, total=False):
    slots: dict[str, StoredValue]
    asked: str


Status = Literal["question", "search", "rephrase"]


class TurnResult(TypedDict):
    status: Status
    search: SearchRequest | None
    question: Question | None
    state: DialogueState
