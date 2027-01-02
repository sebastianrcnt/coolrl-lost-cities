import json

import jax.numpy as jnp
import numpy as np

from lost_cities_jax import engine
from scripts import lcss, lcss22


def test_every_answer_wins_in_the_engine_whatever_else_is_played():
    """Play every move that draws the last card with the rules engine and compare the scores."""
    items = lcss22.load()["items"]
    assert len(items) == 2 * 3 * lcss22.PAIRS
    assert all(map(lcss22.settled, items))
    for item in items[::12]:
        pos = lcss.rebuild(item)
        state = engine.State(*(jnp.asarray(x[0]) for x in lcss.stack([pos])))
        mask = np.asarray(engine.legal_action_mask(state))
        ends = [a for a in np.flatnonzero(mask) if a % 6 == engine.DRAW_DECK]
        lead = {}
        for a in ends:
            after, _, done = engine.step(state, int(a))
            assert done
            mine, rival = np.asarray(engine.board_score(after))
            lead[int(a)] = mine - rival
        options = [lead[o["action"]] for o in item["options"]]
        best = options.pop(item["answer"])
        assert best == max(lead.values()) and best >= max(options) + lcss22.LEAD


def test_pairs_change_their_answer_and_habits_fail():
    items = lcss22.load()["items"]
    for a, b in lcss22.pairs(items):
        moves = [
            (i["options"][i["answer"]]["card"], i["options"][i["answer"]]["play"]) for i in (a, b)
        ]
        assert moves[0] != moves[1]
    habits = lcss22.shortcuts(items)
    assert lcss22.hits(items, habits["점수 계산"]).all()
    for name in ("늘 높은 카드 내기", "늘 낮은 카드 내기", "늘 버리기"):
        assert lcss22.hits(items, habits[name]).mean() < 0.1


def test_the_web_exam_holds_whole_pairs_of_the_test():
    data = json.loads(lcss22.EXAM.read_text())
    bank = lcss22.load()
    source = {i["id"]: i for i in bank["items"]}
    assert data["bank"] == bank["sha256"] and data["sha256"] == lcss.digest(data["questions"])
    assert all(len(p) == 2 for p in lcss22.pairs(data["questions"]))
    kinds = [q["type"] for q in data["questions"]]
    assert all(kinds.count(k) == 2 * lcss22.EXAM_PAIRS for k in lcss22.KINDS)
    for q in data["questions"]:
        item = source[q["id"]]
        assert q["answer"] == item["answer"] and q["deck"] == item["deck"]
        assert [o["card"] for o in q["options"]] == [o["card"] for o in item["options"]]
