"""Names never reach the model; city names stay intact."""

import pytest

from fake_model import FakeModel
from tests.helpers import TODAY, reply
from train_agent import handle_turn
from train_agent.agent import default_agent


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Анне Ростовой билет в Ростов", "[ЧЕЛОВЕК_1] билет в Ростов"),
        ("Орлову П.И. из Орла", "[ЧЕЛОВЕК_1] из Орла"),
        ("Купи билет Сидорову", "Купи билет [ЧЕЛОВЕК_1]"),
        ("Королев едет в Тверь", "[ЧЕЛОВЕК_1] едет в Тверь"),
        ("Петрову А. В. и Петрову И. С.", "[ЧЕЛОВЕК_1] и [ЧЕЛОВЕК_2]"),
    ],
)
def test_masking(text, expected):
    masked = default_agent().anonymizer.mask(text)
    assert masked is not None
    assert masked.masked == expected


@pytest.mark.parametrize("name", ["Orlov", "Вера", "Надежду"])
def test_transliterated_and_word_like_names_are_hidden(name):
    model = FakeModel([reply("Москва", "Казань", "завтра", who="self")] * 2)
    result = handle_turn(f"Билет {name} из Москвы в Казань завтра", None, TODAY, model)
    assert result["question"] is not None
    assert result["question"]["slot"] == "traveller"
    assert all(name not in call for call in model.calls)


@pytest.mark.parametrize(
    "text",
    ["Нужен билет маме", "Орлов и я едем", "Мне и Орлову билет", "Купи Сидорову билет", "Отправьте Петровых"],
)
def test_ticket_is_never_given_to_author_instead(text):
    answer = reply("Москва", "Казань", "завтра", who="self")
    result = handle_turn(f"{text} из Москвы в Казань завтра", None, TODAY, FakeModel([answer] * 2))
    assert result["question"] is not None
    assert result["question"]["slot"] == "traveller"


def test_mismatched_initials_do_not_pick_employee():
    answer = reply("Москва", "Казань", "завтра", who="[ЧЕЛОВЕК_1]")
    result = handle_turn("Пушкину А. С. из Москвы в Казань завтра", None, TODAY, FakeModel([answer] * 2))
    assert result["question"] is not None
    assert result["question"]["slot"] == "traveller"


def test_user_label_injection_rephrases_before_model_call():
    model = FakeModel([])
    result = handle_turn("[ЧЕЛОВЕК_1] из Москвы в Казань завтра", None, TODAY, model)
    assert result["status"] == "rephrase"
    assert model.calls == []
