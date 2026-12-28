"""Validate the packed GPU restart bank against the Game layout and scoring rules."""

import sys
from pathlib import Path

import numpy as np


def check(f):
    # 24 rings, each storing 512 Game structs of 1168 bytes.
    x = np.fromfile(f, "<i4")
    seen, used = x[:48].reshape(2, 24)
    states = x[48:].reshape(24, 512, 292)
    assert (seen >= 0).all() and (used >= 0).all()
    assert (used[seen == 0] == 0).all()
    checked = 0
    for b, k in enumerate(seen):
        if not k:
            continue
        g = states[b, : min(k, 512)]
        checked += len(g)
        i = np.arange(len(g))
        rng, rnd, carry, turn, ptr, step, margin = g[:, :7].T
        assert (rng != 0).all() and ((turn == 0) | (turn == 1)).all()
        assert (carry[rnd == 0] == 0).all()
        deck, loc = g[:, 7:67], g[:, 67:127]
        pile = g[:, 187:247].reshape(-1, 5, 12)
        sizes = g[:, 247:252]
        col = g[:, 252:].reshape(-1, 2, 5, 4)
        top, wagers, length, points = np.moveaxis(col, -1, 0)
        assert ((rnd >= 0) & (rnd < 3) & (step < 400) & (step >= ptr - 16)).all()
        assert (np.sort(deck, axis=1) == np.arange(60)).all()
        assert np.array_equal(np.take_along_axis(loc, deck, 1) == 0, np.arange(60) >= ptr[:, None])
        assert ((loc >= 0) & (loc <= 5)).all()
        assert ((loc == 1).sum(1) == 8).all() and ((loc == 2).sum(1) == 8).all()
        left = 60 - ptr
        assert ((left > 0) & (left <= 30)).all()
        assert (np.select([left > 20, left > 10, left > 5], [0, 1, 2], 3) == b // 6).all()
        assert ((length[i, turn] > 0).sum(1) == b % 6).all()
        assert ((sizes >= 0) & (sizes <= 12)).all()
        pile_ids = np.where(np.arange(12) < sizes[:, :, None], pile, 60).reshape(-1, 60)
        assert np.array_equal(
            np.sort(pile_ids, axis=1), np.sort(np.where(loc == 5, np.arange(60), 60), axis=1)
        )
        board = loc.reshape(-1, 1, 5, 12) == np.array([3, 4])[None, :, None, None]
        rank = np.where(np.arange(12) < 3, 0, np.arange(12) - 1)
        assert np.array_equal(board.sum(-1), length)
        assert np.array_equal(board[:, :, :, :3].sum(-1), wagers)
        assert np.array_equal((board * rank).sum(-1), points)
        assert np.array_equal((board * rank).max(-1), top)
        score = np.where(length > 0, (points - 20) * (1 + wagers) + 20 * (length >= 8), 0).sum(2)
        assert np.array_equal(score[:, 0] - score[:, 1], margin)
    print(f, "verified", checked, "starts", used.sum(), "counts", used.reshape(4, 6).tolist())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: check_restarts.py CHECKPOINT.bank [...]")
    for path in sys.argv[1:]:
        check(Path(path))
