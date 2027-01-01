"""The bit-packed playouts must follow the JAX engine move by move."""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax import halving, halving_native
from lost_cities_jax.engine import board_score, legal_action_mask, reset, step
from lost_cities_jax.expert_v5 import _scores
from lost_cities_jax.types import N_DRAW_SOURCES, N_PLACE_TYPES

ROOT = Path(__file__).parents[2]
# Raise this for a long check.
GAMES = int(os.environ.get("HALVING_GAMES", 256))


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("g++ is missing")
    path = tmp_path_factory.mktemp("kernel") / "cpu.so"
    env = {**os.environ, "CPU": "1"}
    subprocess.run(["bash", ROOT / "rocm/halving.sh", path], check=True, env=env)
    return halving_native.Kernel(path)


def _pointer(x):
    return x.ctypes.data_as(ctypes.c_void_p)


@pytest.mark.parametrize("rule", ["uniform", "strict"])
def test_every_position_matches_the_engine(kernel, rule):
    n = GAMES
    boards = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(4), n))
    places = jnp.arange(8 * N_PLACE_TYPES)

    @jax.jit
    def look(boards, key):
        keys = jax.random.split(key, n)
        pick = jax.vmap(lambda b, k: halving.playout_action(b, k, rule))(boards, keys)
        rows = jnp.arange(n)
        return (
            pick,
            jax.vmap(lambda b: halving.placements(b, "strict"))(boards),
            jax.vmap(lambda b: jax.vmap(lambda p: halving.draw_source(b, p))(places))(boards),
            jax.vmap(legal_action_mask)(boards)[:, ::N_DRAW_SOURCES],
            jax.vmap(board_score)(boards),
            boards.deck_order[rows, jnp.minimum(boards.draw_ptr, 59)],
            jax.vmap(step)(boards, pick)[0],
        )

    seen = 0
    for ply in range(400):
        live = ~np.asarray(boards.done)
        if not live.any():
            break
        pick, allowed, source, legal, score, stock, after = jax.tree.map(
            np.asarray, look(boards, jax.random.fold_in(jax.random.PRNGKey(5), ply))
        )
        packed = halving_native.pack(boards)
        each = np.repeat(np.arange(n), 16)
        cards = halving_native.moves(packed, each, np.tile(np.arange(16) * 6, n))[:, 0]
        cards = cards.reshape(n, 8, 2)[:, :, 0]
        move = halving_native.moves(packed, np.arange(n), pick)
        play, discard = np.zeros(n, "u8"), np.zeros(n, "u8")
        sources, points = np.zeros((n, 60, 2), "i4"), np.zeros((n, 2), "i4")
        result = np.zeros(n, halving_native.BOARD)
        kernel.library.halving_inspect(
            _pointer(packed),
            n,
            _pointer(np.c_[move, stock].astype("i4")),
            _pointer(play),
            _pointer(discard),
            _pointer(sources),
            _pointer(points),
            _pointer(result),
        )
        bits = np.left_shift(np.uint64(1), cards.astype("u8"))
        got = np.stack([play[:, None] & bits, discard[:, None] & bits], 2) > 0
        np.testing.assert_array_equal(got[live], allowed[live])
        rows = np.arange(n)[:, None]
        playable = legal.reshape(n, 8, 2)
        same = sources[rows, cards] == source.reshape(n, 8, 2)
        assert (same | ~playable)[live].all()
        np.testing.assert_array_equal(points[live], score[live])
        expected = halving_native.pack(after)
        for name in halving_native.BOARD.names:
            np.testing.assert_array_equal(result[name][live], expected[name][live], name)
        boards = after
        seen += live.sum()
    assert np.asarray(boards.done).all()
    print(f"{rule}: {seen} positions")


@pytest.mark.parametrize("rule", ["uniform", "expert"])
def test_expert_move_matches_v5(kernel, rule):
    n = GAMES
    boards = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(8), n))

    @jax.jit
    def look(boards, key):
        keys = jax.random.split(key, n)
        pick = jax.vmap(lambda b, k: halving.playout_action(b, k, rule))(boards, keys)
        return jax.vmap(_scores)(boards), jax.vmap(step)(boards, pick)[0]

    seen = ties = 0
    for ply in range(150):
        live = ~np.asarray(boards.done)
        if not live.any():
            break
        scores, after = look(boards, jax.random.fold_in(jax.random.PRNGKey(9), ply))
        scores = np.asarray(scores)
        packed = halving_native.pack(boards)
        move, value = np.zeros((n, 3), "i4"), np.zeros(n, "f4")
        kernel.library.halving_expert(_pointer(packed), n, _pointer(move), _pointer(value))
        greedy = scores.argmax(1)
        expected = halving_native.moves(packed, np.arange(n), greedy)
        np.testing.assert_allclose(value[live], scores.max(1)[live], rtol=0, atol=2e-4)
        every = halving_native.moves(packed, np.repeat(np.arange(n), 96), np.tile(np.arange(96), n))
        chosen = (every.reshape(n, 96, 3) == move[:, None]).all(2)
        # Rounding may only reorder moves whose scores are equal up to float error.
        worth = np.where(chosen, scores, -np.inf).max(1)
        np.testing.assert_allclose(worth[live], scores.max(1)[live], rtol=0, atol=2e-4)
        ties += (move != expected).any(1)[live].sum()
        seen += live.sum()
        boards = after
    print(f"{rule}: {seen} positions, {ties} near ties")


@pytest.mark.parametrize("rule", ["strict", "expert"])
def test_playout_means_match(kernel, rule):
    boards = jax.vmap(reset)(jax.random.split(jax.random.PRNGKey(6), 6))
    for ply in range(24):
        keys = jax.random.split(jax.random.PRNGKey(ply), 6)
        move = jax.vmap(lambda b, k: halving.playout_action(b, k, "strict"))(boards, keys)
        boards = jax.vmap(step)(boards, move)[0]
    legal = np.asarray(halving.candidates(boards))
    ids, actions = np.nonzero(legal)
    keep = np.arange(len(ids)) % 5 == 0
    ids, actions = ids[keep], actions[keep]
    n = 4000
    each = np.full(len(ids), n)
    native = (
        kernel.sums(halving_native.pack(boards), ids, actions, each, jax.random.PRNGKey(1), rule)
        / n
    )
    repeat = (
        kernel.sums(halving_native.pack(boards), ids, actions, each, jax.random.PRNGKey(1), rule)
        / n
    )
    np.testing.assert_array_equal(native, repeat)

    @jax.jit
    def margins(i, action, key):
        board = jax.tree.map(lambda x: x[i], boards)
        keys = jax.random.split(key, n)
        return jax.vmap(lambda k: halving.playout(board, action, k, rule))(keys)

    z = []
    for k, (i, action) in enumerate(zip(ids, actions, strict=True)):
        x = np.asarray(margins(i, action, jax.random.PRNGKey(100 + k)))
        z.append((native[k] - x.mean()) / (x.std() * np.sqrt(2 / n) + 1e-9))
    z = np.array(z)
    assert np.abs(z).max() < 4.5
    assert np.sqrt((z**2).mean()) < 1.4
