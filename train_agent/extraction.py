"""Check the model’s proposed slot values against the current message."""

from dataclasses import dataclass, field

from train_agent import prompt
from train_agent.contracts import Model
from train_agent.resources import MODEL
from train_agent.slot_values import Value
from train_agent.slots import SLOTS, Turn


@dataclass
class Reading:
    values: dict[str, Value] = field(default_factory=dict)
    rejected: set[str] = field(default_factory=set)


def check(data: dict[str, str | None], turn: Turn, skip: set[str]) -> Reading:
    reading = Reading()
    for name, slot in SLOTS.items():
        if name in skip:
            continue
        result = slot.ground(data[slot.model_field], turn)
        if result.value is not None:
            reading.values[name] = result.value
        if not result.accepted:
            reading.rejected.add(name)
    return reading


def _combine(first: Reading | None, second: Reading) -> Reading:
    """Keep every field that passed in either attempt; reject only what failed in both."""
    if first is None:
        return second
    values = {**first.values, **second.values}
    for name in second.rejected - first.rejected:
        if name in first.values:
            values[name] = first.values[name]
    return Reading(values, first.rejected & second.rejected)


def extract(turn: Turn, asked: str | None, skip: set[str], model: Model) -> Reading | None:
    """At most two calls. None only if neither reply could be parsed."""
    reason = None
    reading = None
    for _ in range(2):
        try:
            raw = model.complete(prompt.build_prompt(turn.masked, asked, reason))
        except OSError:
            continue
        data = prompt.parse(raw)
        if data is None:
            reason = MODEL["invalid_json"]
            continue
        latest = check(data, turn, skip)
        if not latest.rejected:
            return _combine(reading, latest)
        reading = _combine(reading, latest)
        # retry with field names only to avoid repeating invented personal data
        fields = ", ".join(SLOTS[name].model_field for name in sorted(latest.rejected))
        reason = MODEL["unsupported"].format(fields=fields)
    return reading
