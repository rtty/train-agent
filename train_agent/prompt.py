"""Build prompts and validate the structure of model replies."""

import json
import re

from train_agent.resources import INSTRUCTION, LANGUAGE, MODEL

FIELDS = ("origin", "destination", "date_text", "time_of_day", "traveller")


def build_prompt(masked: str, asked: str | None, rejected: str | None) -> str:
    times = ", ".join(f'"{time}"' for time in LANGUAGE["time_of_day"])
    parts = [INSTRUCTION.format(times=times)]
    if asked:
        parts.append(MODEL["context"].format(slot=asked))
    if rejected:
        parts.append(MODEL["retry"].format(reason=rejected))
    parts.append(f"<message>\n{masked}\n</message>")
    return "\n".join(parts)


def parse(raw: object) -> dict[str, str | None] | None:
    if not isinstance(raw, str):
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(data, dict) or not all(k in data for k in FIELDS):
        return None
    if not all(data[k] is None or (isinstance(data[k], str) and data[k].strip()) for k in FIELDS):
        return None
    return {k: (data[k] or "").strip() or None for k in FIELDS}
