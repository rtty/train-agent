"""Render a turn in the same notation as the scenario descriptions."""

from train_agent.contracts import TurnResult


def format_result(result: TurnResult) -> str:
    if result["status"] == "search" and (search := result["search"]):
        parts = [f"search: {search['origin_id']} -> {search['destination_id']}", search["date"]]
        if search["time_of_day"] is not None:
            parts.append(search["time_of_day"])
        parts.append(f"traveller {search['traveller']}")
        return ", ".join(parts)
    if result["status"] == "question" and (question := result["question"]):
        text = f"question: slot {question['slot']}"
        if question["options"]:
            text += ", options " + " и ".join(sorted(question["options"]))
        return text
    if result["status"] == "rephrase":
        return "rephrase"
    raise ValueError(f"Invalid payload for status {result['status']!r}")


def comparison(expected: str, result: TurnResult) -> str:
    return f"expected: {expected}\nactual:   {format_result(result)}"
