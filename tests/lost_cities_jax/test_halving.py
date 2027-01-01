"""Sequential Halving: public information, budget, legality and playout rules."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax import halving
from lost_cities_jax.engine import legal_action_mask, reset, reset_from_order, step
from lost_cities_jax.types import DISCARD, N_CARDS, N_DRAW_SOURCES, N_PLACE_TYPES


def _batch(*boards):
    return jax.tree.map(lambda *x: jnp.stack(x), *boards)


@pytest.mark.parametrize("seat", [0, 1])
def test_choice_ignores_real_hidden_cards(seat):
    order = np.arange(N_CARDS)
    other = order.copy()
    hidden = 8 * (1 - seat) + 3
    other[[hidden, 31]] = other[[31, hidden]]
    other[40:] = other[40:][::-1]
    key = jax.random.PRNGKey(3)
    picks = [
        halving.choose(
            _batch(reset_from_order(o, seat)), np.array([True]), key, "strict", 2000, chunk=4096
        )
        for o in (order, other)
    ]
    assert picks[0][0] == picks[1][0]


def test_budget_schedule_and_inactive_boards(monkeypatch):
    boards = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(1), 3))
    legal = np.asarray(halving.candidates(boards))
    calls = []

    def fake(boards, ids, actions, used, key, rule):
        ids, actions = ids[used], actions[used]
        calls.append((ids, actions))
        total = np.zeros((3, 96))
        np.add.at(total, (ids, actions), actions)  # larger action ids are better
        return total

    monkeypatch.setattr(halving, "_run", fake)
    active = np.array([True, False, True])
    moves, spent = halving.choose(boards, active, jax.random.PRNGKey(0), "loose", 1000, 10_000)
    for b in (0, 2):
        size = legal[b].sum()
        stages = int(np.ceil(np.log2(size)))
        assert moves[b] == np.flatnonzero(legal[b]).max()
        for ids, actions in calls[:stages]:
            counts = np.bincount(actions[ids == b], minlength=96)
            assert set(counts[counts > 0]) == {1000 // (size * stages)}
            assert (counts > 0).sum() == size
            size = (size + 1) // 2
        assert size == 1
    assert all((ids != 1).all() for ids, _ in calls)
    assert spent == sum(len(ids) for ids, _ in calls) <= 2000


@pytest.mark.parametrize("rule", halving.RULES)
def test_playout_moves_are_legal_to_the_end(rule):
    @jax.jit
    def run(key):
        def body(carry):
            board, ok = carry
            move = halving.playout_action(board, jax.random.fold_in(key, board.step_count), rule)
            return step(board, move)[0], ok & legal_action_mask(board)[move]

        # An illegal move is a no-op, so stop on it instead of looping.
        return jax.lax.while_loop(lambda c: ~c[0].done & c[1], body, (reset(key), True))

    board, ok = jax.vmap(run)(jax.random.split(jax.random.PRNGKey(9), 256))
    assert ok.all() and board.done.all()


def test_hopeless_colors_stay_closed():
    board = reset_from_order(jnp.arange(N_CARDS))  # p0 holds wagers and 2..6 of color 0
    assert halving.promising(board, "loose")[0, 0]
    late = board._replace(draw_ptr=jnp.int32(58))
    for rule in ("loose", "strict"):
        assert not halving.promising(late, rule).any()
        keys = jax.random.split(jax.random.PRNGKey(2), 64)
        moves = jax.vmap(lambda k: halving.playout_action(late, k, rule))(keys)
        assert (moves // N_DRAW_SOURCES % N_PLACE_TYPES == DISCARD).all()


def test_wager_copies_are_one_candidate():
    board = _batch(reset_from_order(jnp.arange(N_CARDS)))
    kept = np.asarray(halving.candidates(board))[0].reshape(8, -1).any(1)
    np.testing.assert_array_equal(kept, [True, False, False, True, True, True, True, True])


def test_finds_the_winning_last_play():
    # One card left. Playing the 10 on an open color is worth 10 points.
    board = reset_from_order(jnp.r_[11, jnp.arange(12, 19), jnp.arange(24, 32), 0:11, 19:24, 32:60])
    loc = board.card_loc.at[jnp.arange(3, 10)].set(3)
    board = board._replace(
        card_loc=loc,
        draw_ptr=jnp.int32(59),
        col_top=board.col_top.at[0, 0].set(8),
        col_len=board.col_len.at[0, 0].set(7),
    )
    move, _ = halving.choose(
        _batch(board), np.array([True]), jax.random.PRNGKey(0), "strict", 2000, chunk=4096
    )
    assert move[0] // N_DRAW_SOURCES == 0  # slot 0, play


def test_allowed_restricts_the_candidates():
    boards = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(2), 2))
    legal = np.asarray(halving.candidates(boards))
    allowed = np.zeros_like(legal)
    for b in range(2):
        allowed[b, np.flatnonzero(legal[b])[[1, 4, 7]]] = True
    args = np.array([True, True]), jax.random.PRNGKey(0), "strict", 600, 4096
    moves, _ = halving.choose(boards, *args, allowed=allowed)
    assert allowed[np.arange(2), moves].all()
    full, _ = halving.choose(boards, *args)
    same, _ = halving.choose(boards, *args, allowed=np.ones_like(legal))
    np.testing.assert_array_equal(full, same)
