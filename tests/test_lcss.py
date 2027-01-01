import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.engine import _apply_legal_step, board_score, reset_from_order
from scripts import lcss
from scripts.lcss_rollout import deal, legal, playouts, v5_rule


def bases(n=60, seed=3):
    """Random legal positions, without the self-play that needs a checkpoint."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        loc, table = np.zeros(60, int), int(rng.integers(12, 44))
        cards = rng.permutation(60)
        k = rng.integers(3, table // 2 + 1, size=2)
        loc[cards[:8]] = lcss.H
        loc[cards[8 : 8 + k[0]]] = lcss.M
        loc[cards[8 + k[0] : 8 + k.sum()]] = lcss.R
        loc[cards[8 + k.sum() : 8 + table]] = lcss.P
        piles = [rng.permutation([c for c in np.flatnonzero(loc == lcss.P) if c // 12 == s])
                 .astype(int).tolist() for s in range(5)]  # fmt: skip
        out.append(lcss.Pos(loc, piles))
    return out


def replay(item):
    s = reset_from_order(jnp.array(item["deck"], jnp.int8), item["first"])
    for a in item["actions"]:
        assert legal(jax.tree.map(lambda x: np.asarray(x)[None], s))[0, a]
        s = _apply_legal_step(s, a)
    return s


def test_history_reaches_the_position_in_both_engines():
    for pos in bases(12):
        item = dict(lcss.history(pos, 1), deck_left=pos.deck)
        assert lcss.rebuild(item).key() == pos.key()
        end = replay(item)
        want = lcss.stack([pos])
        for name in ("draw_ptr", "col_top", "col_hs", "col_len", "pile_len", "to_move"):
            np.testing.assert_array_equal(getattr(end, name), getattr(want, name)[0], name)
        for pile, size, stored in zip(end.pile, end.pile_len, pos.piles):
            assert pile[: int(size)].tolist() == stored
        seen = np.asarray(want.card_loc[0])
        np.testing.assert_array_equal(np.asarray(end.card_loc)[seen > 0], seen[seen > 0])


def test_points_match_the_engine():
    for pos in bases(12, 5):
        s = jax.tree.map(lambda x: jnp.asarray(x[0]), lcss.stack([pos]))
        before = board_score(s)[0]
        for move in lcss.legal_moves(pos):
            after = board_score(_apply_legal_step(s, lcss.action(pos, move)))[0]
            assert after - before == lcss.gain(pos, *move[:2])


def test_moves_are_legal_and_complete_up_to_equal_wagers():
    pos = bases(30, 7)
    for p, mask in zip(pos, legal(lcss.stack(pos))):
        found = set()
        for card, play, draw in lcss.legal_moves(p, True):
            found |= set(lcss.equivalents(p, dict(card=card, play=play, draw=draw)))
        assert found == set(np.flatnonzero(mask))


def test_deal_keeps_everything_the_mover_sees():
    pos = bases(1)[0]
    s = jax.tree.map(lambda x: jnp.asarray(x[0]), lcss.stack([pos]))
    hands = set()
    for k in range(5):
        d, _ = deal(s, jax.random.PRNGKey(k))
        loc, seen = np.asarray(d.card_loc), np.asarray(s.card_loc)
        np.testing.assert_array_equal(loc[seen > 0], seen[seen > 0])
        assert (loc == 2).sum() == 8
        assert sorted(d.deck_order[int(d.draw_ptr) :].tolist()) == np.flatnonzero(loc == 0).tolist()
        hands.add(tuple(np.flatnonzero(loc == 2)))
    assert len(hands) > 1


def test_last_card_playouts_equal_the_points():
    # Taking the last card ends the round, so a playout must return the exact margin.
    pos = [p for p in (lcss.late(b, np.random.default_rng(1), 1) for b in bases(40)) if p][:5]
    for i, p in enumerate(pos):
        moves = lcss.legal_moves(p)
        got = playouts(v5_rule, lcss.stack(pos), [i] * len(moves),
                       [lcss.action(p, m) for m in moves], 2, 0)  # fmt: skip
        base = sum(
            lcss.points(p.cards(lcss.M, s)) - lcss.points(p.cards(lcss.R, s)) for s in range(5)
        )
        for m, x in zip(moves, got):
            assert (x == base + lcss.gain(p, *m[:2])).all()


@pytest.mark.parametrize("name", ["bonus", "wager", "late_open"])
def test_exact_twins_flip(name):
    rng = np.random.default_rng(2)
    sets, _, _ = lcss.generate(
        name, bases(400), rng, 0, 3, 400, {}, True, set(), log=lambda *a, **k: None
    )
    assert len(sets) == 3
    items = lcss.pack(sets, rng, "x")
    for number in range(3):
        views = [i for i in items if i["set"] == number]
        flip = [v["options"][v["answer"]]["text"] for v in views if v["role"] == "flip"]
        assert len(set(flip)) == 2
        for v in views:
            values = [o["value"] for o in v["options"]]
            assert values.count(max(values)) == 1 and values[v["answer"]] == max(values)
            assert lcss.note(v)
    assert lcss.tally(items, [i["answer"] for i in items])[f"{lcss.TYPES[name][0]} A"]["set"] == 1


def test_early_twins_change_only_the_support():
    rng, found = np.random.default_rng(4), {name: 0 for name in lcss.EARLY}
    for pos in bases(3000, 9):
        pos.loc = pos.loc.copy()
        early = lcss.late(pos, rng, 32) if pos.deck < 30 else pos
        for name in lcss.EARLY:
            made = early and lcss.TYPES[name][1](early, rng)
            if not made:
                continue
            p, q, facts = made
            found[name] += 1
            assert p.valid() and q.valid() and p.deck == q.deck >= 30
            assert set(np.flatnonzero(p.loc != q.loc)) == set(facts["changed"])
            assert p.piles == q.piles and p.loc[facts["card"]] == q.loc[facts["card"]] == lcss.H
    assert min(found.values()) > 5


@pytest.mark.parametrize(
    "split", ["dev", "test", "human", "early-dev", "early-test", "early-human"]
)
def test_stored_banks(split):
    if not (lcss.BANKS / f"{split}.json").exists():
        pytest.skip("Not built")
    lcss.verify(split)
