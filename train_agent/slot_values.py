"""Slot values for dialogue state. An absent key means the slot has not been mentioned."""

from dataclasses import dataclass

from train_agent.contracts import StoredValue


@dataclass(frozen=True, slots=True)
class Resolved:
    value: str


@dataclass(frozen=True, slots=True)
class Ambiguous:
    options: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    """The user supplied a value that could not be resolved."""


@dataclass(frozen=True, slots=True)
class Unordered:
    """Two cities were named without prepositions: which one is the destination is unknown."""

    first: tuple[str, ...]
    second: tuple[str, ...]


Value = Resolved | Ambiguous | Unknown | Unordered


def dump(slots: dict[str, Value]) -> dict[str, StoredValue]:
    result: dict[str, StoredValue] = {}
    for name, item in slots.items():
        match item:
            case Resolved(value):
                result[name] = {"kind": "Resolved", "value": value}
            case Ambiguous(options):
                result[name] = {"kind": "Ambiguous", "options": list(options)}
            case Unordered(first, second):
                result[name] = {"kind": "Unordered", "first": list(first), "second": list(second)}
            case Unknown():
                result[name] = {"kind": "Unknown"}
    return result


def load(data: dict[str, StoredValue]) -> dict[str, Value]:
    result: dict[str, Value] = {}
    for name, item in data.items():
        match item["kind"]:
            case "Resolved":
                result[name] = Resolved(item["value"])
            case "Ambiguous":
                result[name] = Ambiguous(tuple(item["options"]))
            case "Unordered":
                result[name] = Unordered(tuple(item["first"]), tuple(item["second"]))
            case "Unknown":
                result[name] = Unknown()
            case _:
                raise ValueError(f"Неизвестное состояние поля {name}")
    return result
