"""Run every turn from the supplied scenarios and check the outgoing messages."""

import json
import re
from datetime import date

import pytest

from fake_model import FakeModel
from train_agent import handle_turn
from train_agent.agent import DATA
from train_agent.contracts import SearchRequest, TurnResult
from train_agent.scenarios import comparison, format_result

FIXTURES = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
TODAY = date.fromisoformat(FIXTURES["today"])


def sent_message(prompt: str) -> str:
    match = re.search(r"<message>\n(.*)\n</message>", prompt, re.S)
    assert match
    return match[1]


def assert_expected(result: TurnResult, expected: str) -> None:
    assert (result["search"] is not None) == (result["status"] == "search")
    assert (result["question"] is not None) == (result["status"] == "question")
    if result["search"] is not None:
        assert result["search"].keys() == SearchRequest.__required_keys__

    # ignore quoted prompts and explanations around the expected outcome
    outcome = re.search(r"\b(?:search: [^.]+|question: [^.]+|rephrase\b)", expected)
    if outcome:
        assert format_result(result) == outcome[0]
        return

    # check the documented fallback where the fixture leaves recovery open
    assert "в поиск не уходит" in expected, f"Unsupported expectation: {expected}"
    assert result["question"] is not None
    assert result["question"]["slot"] == "destination"
    assert result["question"]["options"] == []


def scenario_cases():
    yield from FIXTURES["scenarios"]
    # retry fixtures lack names, so replay a masked turn after invalid JSON
    case = next(case for case in FIXTURES["scenarios"] if case["id"] == "S05")
    turn = case["turns"][0]
    yield {
        "id": f"{case['id']}-retry",
        "turns": [{**turn, "model_responses": ["{}", *turn["model_responses"]]}],
    }


@pytest.mark.parametrize("scenario", list(scenario_cases()), ids=lambda case: case["id"])
def test_scenario(scenario, capsys):
    state = None
    assert scenario["turns"]
    for number, turn in enumerate(scenario["turns"], start=1):
        model = FakeModel(turn["model_responses"])
        result = handle_turn(turn["user"], state, TODAY, model)
        expected = turn["expected"]
        messages = [sent_message(prompt) for prompt in model.calls]
        with capsys.disabled():
            print(f"\n{scenario['id']} · ход {number} · {turn['user']}")
            for index, sent in enumerate(messages):
                print(f"model.calls[{index}]: {sent}")
            if not messages:
                print("model.calls: []")
            print(comparison(expected, result))

        assert_expected(result, expected)
        masked = re.search(r"Сообщение в вызове модели: '([^']+)'", expected)
        message = masked[1] if masked else turn["user"]
        assert messages == [message] * len(turn["model_responses"])

        state = result["state"]
        dumped = json.dumps(state, ensure_ascii=False)
        assert not re.search(r"Орлов|Ростов|Корол|Пушкин|Иванов", dumped)
        assert turn["user"] not in dumped
