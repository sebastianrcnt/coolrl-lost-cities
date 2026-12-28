import json

import pytest

from scripts.serve_card_lan import save_move


def move():
    return {
        "game": "a" * 32,
        "id": "b" * 32,
        "actions": [6, 24],
        "action": 24,
        "player": 1,
        "before": {"round": {"toMove": 1}},
    }


def test_retries_are_idempotent_and_branches_survive(tmp_path):
    save_move(tmp_path, move(), "model")
    save_move(tmp_path, move(), "model")
    save_move(tmp_path, dict(move(), id="c" * 32, actions=[6, 33], action=33), "model")
    records = [json.loads(p.read_text()) for p in tmp_path.glob("*/*.json")]
    assert sorted(r["action"] for r in records) == [24, 33]
    assert all(r["checkpoint"] == "model" for r in records)


@pytest.mark.parametrize(
    "change", [{"game": "../bad"}, {"id": "/tmp"}, {"player": 0}, {"action": 96}]
)
def test_rejects_invalid_move(tmp_path, change):
    with pytest.raises(ValueError):
        save_move(tmp_path, {**move(), **change}, "model")
    assert not list(tmp_path.iterdir())
