"""Clarifications and model failures."""

import json
import shutil
from datetime import timedelta

import pytest

from fake_model import FakeModel
from tests.helpers import TODAY, reply
from train_agent import handle_turn
from train_agent.agent import DATA, Agent


def turn(text, state=None, *responses):
    model = FakeModel(list(responses) or [reply()] * 2)
    return handle_turn(text, state, TODAY, model)


def test_bare_cities_ask_direction():
    swapped = reply("Казань", "Москва", "завтра")
    first = turn("Москва Казань завтра", None, swapped, swapped)
    assert first["question"] is not None
    assert first["question"]["options"] == ["P01", "P03"]
    final = turn("в Казань", first["state"])
    assert final["search"] is not None
    assert (final["search"]["origin_id"], final["search"]["destination_id"]) == ("P01", "P03")


@pytest.mark.parametrize("answer, expected", [("на Дону", "P07"), ("в Ярославской области", "P08")])
def test_short_answer_survives_broken_model(answer, expected):
    first = turn("Из Москвы в Ростов завтра", None, reply("Москва", "Ростов", "завтра"))
    final = turn(answer, first["state"], "не JSON", "{}")
    assert final["search"] is not None
    assert final["search"]["destination_id"] == expected


def test_checked_fields_survive_retry():
    wrong = reply("Москва", "Самара", "завтра")
    result = turn("Из Москвы в Казань завтра", None, "не JSON", wrong)
    assert result["question"] is not None
    assert result["question"]["slot"] == "destination"
    assert result["state"]["slots"]["origin"] == {"kind": "Resolved", "value": "P01"}


# "Ростов" can be a surname and two different cities


@pytest.mark.parametrize("text", ["Ростов Ростов", "Ростову билет в Ростов", "Королев едет в Тверь"])
def test_doubtful_surname_is_hidden_and_asked(text):
    model = FakeModel([reply()] * 2)
    result = handle_turn(text, None, TODAY, model)
    assert result["question"] is not None
    assert result["question"]["slot"] == "traveller"
    assert all("\n<message>\n[ЧЕЛОВЕК_1] " in call for call in model.calls)


def test_city_is_asked_after_passenger():
    first = turn("Ростов Ростов")
    second = turn("мне", first["state"])
    assert second["question"] is not None
    assert (second["question"]["slot"], second["question"]["options"]) == ("destination", [])


def test_both_directions_are_rostov():
    state = turn("Из Ростова в Ростов завтра")["state"]
    state = turn("на Дону", state)["state"]
    result = turn("Великий", state)
    assert result["search"] is not None
    assert (result["search"]["origin_id"], result["search"]["destination_id"]) == ("P08", "P07")


def test_employee_named_rostov(tmp_path):
    shutil.copytree(DATA, tmp_path, dirs_exist_ok=True)
    path = tmp_path / "employees.json"
    employees = json.loads(path.read_text(encoding="utf-8"))
    employees.append({"id": "E006", "last_name": "Ростов", "first_name": "Иван", "middle_name": "Петрович"})
    path.write_text(json.dumps(employees, ensure_ascii=False), encoding="utf-8")
    result = Agent(tmp_path).handle("Ростову билет в Ростов", None, TODAY, FakeModel([reply()] * 2))
    assert result["question"] is not None
    assert result["question"]["options"] == ["E002", "E006"]


@pytest.mark.parametrize("who", ["self", "[ЧЕЛОВЕК_1]"])
def test_visit_does_not_change_passenger(who):
    answer = reply("Москва", "Казань", "завтра", who=who)
    result = turn("Я еду из Москвы в Казань завтра к Орлову", None, answer)
    assert result["search"] and result["search"]["traveller"] == "self"


def test_shared_recipient_preposition():
    answer = reply("Москва", "Казань", "завтра", who="[ЧЕЛОВЕК_1]")
    result = turn("Билет для Петра Орлова или Дмитрия Королёва из Москвы в Казань завтра", None, answer)
    assert result["question"] and result["question"]["options"] == ["E001", "E003"]


@pytest.mark.parametrize(("text", "time"), [("Добрый день!", None), ("Добрый вечер! Утром", "утро")])
def test_greeting_is_not_travel_time(text, time):
    result = turn(f"{text} Из Москвы в Казань завтра")
    assert result["search"] and result["search"]["time_of_day"] == time


def test_negative_city_reply():
    first = turn("Из Москвы в Ростов завтра")
    result = turn("не на Дону", first["state"])
    assert result["question"] == first["question"]


def test_retry_keeps_verified_passenger():
    first = reply("Москва", "Самара", "завтра", who="[ЧЕЛОВЕК_1]")
    second = reply("Москва", "Казань", "завтра", who="self")
    result = turn("Купи Орлову билет из Москвы в Казань завтра", None, first, second)
    assert result["search"] and result["search"]["traveller"] == "E001"


def test_unknown_city_requires_matching_direction_and_rejects_common_words():
    bad = reply("Неизвестныйгород", "билет", "завтра")
    good = reply("Москва", "Неизвестныйгород", "завтра")
    result = turn("Билет из Москвы в Неизвестныйгород завтра", None, bad, good)
    assert result["question"] is not None
    assert result["question"]["slot"] == "destination"
    assert result["state"]["slots"]["origin"] == {"kind": "Resolved", "value": "P01"}


def test_date_reply_survives_broken_model():
    first = turn("Из Москвы в Казань", None, reply("Москва", "Казань"))
    assert first["question"] and first["question"]["slot"] == "date"
    final = turn("завтра", first["state"], "не JSON", "{}")
    assert final["search"] and final["search"]["date"] == "2026-12-25"


@pytest.mark.parametrize("answer", ["любое", "без разницы", "Всё равно"])
def test_any_time_clears_ambiguous_time_of_day(answer):
    first = turn("Из Москвы в Казань завтра утром или вечером", None, reply("Москва", "Казань", "завтра"))
    assert first["question"] and first["question"]["slot"] == "time_of_day"
    final = turn(answer, first["state"])
    assert final["search"] and final["search"]["time_of_day"] is None


def test_via_and_locative_cities_do_not_become_destination():
    via = turn("Из Москвы в Казань через Пушкин завтра", None, reply("Москва", "Казань", "завтра"))
    assert via["search"] and via["search"]["destination_id"] == "P03"
    loc = turn("Я живу в Москве, нужен билет из Казани завтра", None, reply("Казань", None, "завтра"))
    assert loc["question"] and loc["question"]["slot"] == "destination"
    assert loc["state"]["slots"]["origin"] == {"kind": "Resolved", "value": "P03"}


def test_expired_date_is_dropped_from_state():
    first = turn("Из Москвы завтра", None, reply("Москва", None, "завтра"))
    assert first["state"]["slots"]["date"] == {"kind": "Resolved", "value": "2026-12-25"}
    model = FakeModel([reply(None, "Казань")])
    later = handle_turn("в Казань", first["state"], TODAY + timedelta(days=2), model)
    assert later["question"] and later["question"]["slot"] == "date"
