"""Run recorded scenarios, a single request, or an interactive dialogue."""

import argparse
import json
import os
import re
import sys
from datetime import date

from fake_model import FakeModel
from openai_model import OpenAIModel
from train_agent.agent import DATA, handle_turn
from train_agent.contracts import DialogueState, TurnResult
from train_agent.scenarios import comparison

SCENARIO_ID = re.compile(r"[sSсС]?(\d{1,2})")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train-agent",
        description="Без аргументов открывает диалог с настоящей моделью.",
    )
    parser.add_argument("items", nargs="*", help="номера сценариев (1, S03, all) или текст запроса")
    parser.add_argument("--openai", action="store_true", help="сценарии прогнать через настоящую модель")
    parser.add_argument("--response", action="append", help="записанный ответ модели для запроса без сети")
    parser.add_argument("--api-key", help="по умолчанию OPENAI_API_KEY")
    parser.add_argument("--url", help="по умолчанию OPENAI_BASE_URL")
    parser.add_argument("--model", help="по умолчанию OPENAI_MODEL")
    parser.add_argument("--today", type=date.fromisoformat, help="текущая дата, ГГГГ-ММ-ДД")
    parser.add_argument("--show-prompt", action="store_true", help="показать, что ушло в модель")
    return parser


def openai_model(args: argparse.Namespace) -> OpenAIModel:
    key = args.api_key or os.getenv("OPENAI_API_KEY")
    name = args.model or os.getenv("OPENAI_MODEL")
    if not key or not name:
        sys.exit("Для настоящей модели задайте OPENAI_API_KEY и OPENAI_MODEL (или --api-key и --model).")
    return OpenAIModel(key, name, args.url or os.getenv("OPENAI_BASE_URL") or None)


def run_turn(
    text: str, state: DialogueState | None, today: date, model: FakeModel | OpenAIModel, show_prompt: bool
) -> TurnResult:
    calls = len(model.calls)
    errors = len(getattr(model, "errors", []))
    print(f"> {text}", flush=True)
    result = handle_turn(text, state, today, model)
    if show_prompt:
        for prompt in model.calls[calls:]:
            print(f"--- в модель ---\n{prompt}\n----------------")
    for error in getattr(model, "errors", [])[errors:]:
        print(f"ошибка модели: {error}", file=sys.stderr)
    shown = {k: v for k, v in result.items() if k != "state" and v is not None}
    print(json.dumps(shown, ensure_ascii=False, indent=2))
    return result


def run_scenarios(numbers: list[str], args: argparse.Namespace) -> None:
    data = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
    by_number = {int(s["id"][1:]): s for s in data["scenarios"]}
    selected = []
    for item in numbers:
        if item == "all":
            selected += by_number.values()
            continue
        number = int(SCENARIO_ID.fullmatch(item)[1])  # ty: ignore[not-subscriptable]
        if number not in by_number:
            sys.exit(f"Нет сценария {item}. Доступны: {', '.join(s['id'] for s in by_number.values())}")
        selected.append(by_number[number])

    today = args.today or date.fromisoformat(data["today"])
    for scenario in selected:
        print(f"\n=== {scenario['id']}: {scenario['title']} (сегодня {today}) ===")
        state = None
        turns = scenario["turns"]
        for number, turn in enumerate(turns, start=1):
            print(f"\n{scenario['id']} · ход {number}/{len(turns)}")
            model = openai_model(args) if args.openai else FakeModel(turn["model_responses"])
            result = run_turn(turn["user"], state, today, model, args.show_prompt)
            print(f"Вызовов модели: {len(model.calls)}")
            print(comparison(turn["expected"], result))
            state = result["state"]


def run_dialog(args: argparse.Namespace) -> None:
    model = openai_model(args)
    state = None
    number = 1
    print("Диалог. Пустая строка или Ctrl+D завершает.")
    while True:
        try:
            text = input(f"Ход {number} · вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            return
        state = run_turn(text, state, args.today or date.today(), model, args.show_prompt)["state"]
        number += 1


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.items:
        run_dialog(args)
    elif all(i == "all" or SCENARIO_ID.fullmatch(i) for i in args.items):
        run_scenarios(args.items, args)
    else:
        if args.response:
            responses = args.response * 2 if len(args.response) == 1 else args.response
            model = FakeModel(responses)
        else:
            model = openai_model(args)
        run_turn(" ".join(args.items), None, args.today or date.today(), model, args.show_prompt)
