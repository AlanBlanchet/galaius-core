"""Invariant: whatever two answers are, the way from one to the other rebuilds the second exactly, or says it cannot; and it is small when
little changed."""

import copy
import json
import random

import pytest
from pydantic import ValidationError

from galaius_core import Repeated


def value(dice: random.Random, depth: int = 0):
    kind = dice.randrange(9 if depth < 3 else 6)
    if kind < 6:
        return [None, True, dice.randrange(5), dice.random(), "", "é\ud800"[:1] + "x" * dice.randrange(4)][kind]
    if kind == 6:
        return {dice.choice(("run_id", "id", "b", "c", "v", "d", "l", "n")): value(dice, depth + 1) for _ in range(dice.randrange(5))}
    return [value(dice, depth + 1) for _ in range(dice.randrange(6))]


def moved(dice: random.Random, held):
    """`held`, a few things changed in it."""
    if isinstance(held, dict) and held and dice.random() < 0.8:
        key = dice.choice(list(held))
        return {**held, key: moved(dice, held[key])} if dice.random() < 0.7 else {other: item for other, item in held.items() if other != key} | {"new": 1}
    if isinstance(held, list) and held and dice.random() < 0.8:
        at = dice.randrange(len(held))
        return dice.choice(([*held[:at], moved(dice, held[at]), *held[at + 1:]], held[at:] + held[:at], [value(dice), *held], held[:at], [*held, held[at]]))
    return value(dice)


@pytest.mark.parametrize("seed", range(400))
def test_the_way_from_any_answer_to_another_rebuilds_it_over_the_wire(seed: int) -> None:
    dice = random.Random(seed)
    held = value(dice)
    for now in (moved(dice, held), value(dice), copy.deepcopy(held)):
        before = copy.deepcopy(held)
        sent = Repeated.model_validate_json(Repeated.since(held, now).model_dump_json())
        assert Repeated.text(sent.after(json.loads(json.dumps(held)))) == Repeated.text(now)
        assert Repeated.text(held) == Repeated.text(before)


def test_a_list_read_again_costs_what_changed_in_it() -> None:
    rows = [{"run_id": f"{index:032x}", "task": f"{index} " + "words " * 200, "last": "", "state": "done"} for index in range(200)]
    held = {"request_id": "a", "runs": rows}
    now = {"request_id": "b", "runs": [{"run_id": "f" * 32, "task": "new", "last": "", "state": "working"}, *rows[:90], {**rows[90], "last": "a line"}, *rows[91:-1]]}
    sent = Repeated.since(held, now).model_dump_json()
    assert sent.count("words") == 0 and len(sent) < 500 < len(json.dumps(now)) / 400


@pytest.mark.parametrize("change", (
    {}, {"l": [[0, 5]]}, {"l": [[-1, 1]]}, {"l": [[0]]}, {"l": [{"i": 9, "c": {"v": 1}}]}, {"d": {"a": {"v": 1}}}, {"l": [{"q": 1}]}, {"l": 3},
    {"l": [[0, 2]] * 200_000}, {"l": [["0", "1"]]}, {"d": {"a": {"d": {}}}},
))
def test_a_change_that_is_not_for_the_answer_held_is_refused(change: dict) -> None:
    sent = Repeated(held="0" * 64, now=Repeated.name([1, 2]), change=change)
    with pytest.raises(ValueError):
        sent.after([1, 3])


def test_an_answer_that_does_not_come_out_as_its_sender_has_it_is_refused() -> None:
    sent = Repeated.since([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        sent.after([2, 2])
    with pytest.raises(ValidationError):
        Repeated(held="x", now="y", change={})
