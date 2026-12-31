"""Small cross-checks of the legal paths used in endgame reports."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.match import match_score


def test_stock_fork_and_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from probe_fork import pair
    from probe_open_witness import decks, hands, take

    a, b = pair(4)
    target = decks(4)[-1]
    for env, ranks, score in ((a, [8, 9, 10], 35), (b, [7, 8, 9, 10], 42)):
        for r in ranks:
            match = hands(env) == (12 * target + r + 1)[:, None]
            assert match.any(1).all()
            slot = jnp.argmax(match, axis=1)
            move = 12 * slot + (target + 1 if r < 10 else 0)
            env, legal = take(env, move)
            assert legal.all()
            if r < 10:
                env, legal = take(env, jnp.full_like(move, 6))
                assert legal.all() and not env.done.any()
        assert env.done.all()
        points = jax.vmap(match_score)(env)
        assert (points[:, 0] == 0).all() and (points[:, 1] == score).all()


def test_generated_quartets(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from probe_open_witness import hands
    from probe_stock_switch import construct, replay

    rng = np.random.default_rng(31)
    rows = [row for _ in range(6) for row in construct(rng)]
    deck, played, place, target = map(np.asarray, zip(*rows, strict=True))
    env, valid = replay(deck.astype(np.int8), played, place, target)
    assert valid
    cards = hands(env)
    for rank in (7, 8, 9, 10):
        assert (cards == (12 * target + rank + 1)[:, None]).any(1).all()
    assert (env.round.col_top[:, 1] == 10 * (np.arange(5) != target[:, None])).all()


def test_investment_sequences(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from probe_wager_stock import bank, control

    env, target = bank(4, 578202)
    assert control(env, target)


def test_opening_rank_sum_ceiling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from eval_open_solvency import ceilings

    foe = jnp.zeros((5, 12), bool)
    cards = jnp.arange(12)
    assert ceilings(foe, cards).tolist() == [54, 54, 54, 54, 52, 49, 45, 40, 34, 27, 19, 10]
    # Opponent used 5,6,7,8,9. Even investing cannot get to twenty.
    foe = foe.at[0, 6:11].set(True)
    assert ceilings(foe, jnp.array([0, 2, 5, 11, 12])).tolist() == [19, 19, 14, 10, 54]


def test_racing_draw_source_and_remaining_cards(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from eval_open_solvency import race_limits

    cards = jnp.array([0, 2, 9, 10])
    foe = jnp.zeros((5, 12), bool)
    draw, pile = race_limits(foe, cards, 3)
    assert draw.tolist() == [10, 10, 18, 19]
    assert pile.tolist() == [19, 19, 27, 19]
    for used, upper in [([7, 9, 10], 19), ([5, 6, 7, 8], 23)]:
        table = foe.at[0, jnp.array(used) + 1].set(True)
        assert int(race_limits(table, cards, 4)[1][0]) == upper


def test_opening_delay_bound(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from eval_open_solvency import delay_needed

    foe = jnp.zeros((5, 12), bool)
    # First card is 8. We need two further ranks. With one stock left,
    # the opponent has to grant at least two extra plays.
    assert [int(delay_needed(foe, 9, d)) for d in (1, 2, 3)] == [2, 1, 0]
    assert int(delay_needed(foe.at[0, 10].set(True), 9, 40)) == 400
    assert int(delay_needed(foe, 2, 3)) == 1
    # Unavailable ranks do not consume turns. 7+8+9 reaches 24 even with 10 gone.
    assert int(delay_needed(foe.at[0, 11].set(True), 8, 3)) == 0


def test_every_opening_inventory(monkeypatch):
    """Compare with a direct descending sweep for all nine-rank subsets."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "scripts/past"))
    from eval_open_solvency import delay_needed, race_limits

    hands = jnp.arange(12)
    stock = jnp.arange(1, 45)
    remaining = jnp.arange(45)
    taken = np.zeros((512, 5, 12), bool)
    expected = np.empty((512, 45, 12), np.int32)
    need = np.empty((512, 12), np.int32)
    for mask in range(512):
        used = {i + 2 for i in range(9) if mask & (1 << i)}
        for r in used:
            taken[mask, 0, r + 1] = True
        for slot in range(12):
            rank = slot - 1 if slot >= 3 else 0
            choices = [i for i in range(10, rank, -1) if i >= 2 and i not in used]
            expected[mask, :, slot] = [rank + sum(choices[: max(0, d - 1)]) for d in range(45)]
            need[mask, slot] = next(
                (t for t in range(1, len(choices) + 1) if rank + sum(choices[:t]) >= 20), 400
            )

    def check(foe):
        draw, pile = jax.vmap(lambda d: race_limits(foe, hands, d))(stock)
        delays = jax.vmap(lambda d: jax.vmap(lambda c: delay_needed(foe, c, d))(hands))(remaining)
        return draw, pile, delays

    draw, pile, delays = jax.jit(jax.vmap(check))(jnp.asarray(taken))
    np.testing.assert_array_equal(draw, expected[:, :-1])
    np.testing.assert_array_equal(pile, expected[:, 1:])
    room = np.maximum(0, np.arange(45) - 1)[None, :, None]
    required = need[:, None, :]
    np.testing.assert_array_equal(
        delays, np.where(required == 400, 400, np.maximum(0, required - room))
    )
