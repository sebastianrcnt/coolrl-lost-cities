"""Load the bit-packed playouts of rocm/halving.hip. The same source also builds for CPUs."""

import ctypes
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.types import (
    LOC_P0_BOARD,
    LOC_P0_HAND,
    N_CARDS,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
)

BOARD = np.dtype(
    [
        ("hand", "u8", 2),
        ("table", "u8", 2),
        ("known", "u8"),
        ("pile", "u8", N_COLORS),
        ("size", "i4", N_COLORS),
        ("turn", "i4"),
        ("drawn", "i4"),
        ("steps", "i4"),
    ]
)
ENTRY = np.dtype(
    [("board", "i4"), ("card", "i4"), ("discard", "i4"), ("source", "i4"), ("first", "i8")]
)
_BITS = np.left_shift(np.uint64(1), np.arange(N_CARDS, dtype=np.uint64))


def _mask(where):
    return (where * _BITS).sum(-1, dtype=np.uint64)


def pack(boards):
    boards = jax.tree.map(np.asarray, boards)
    out = np.zeros(len(boards.done), BOARD)
    loc = boards.card_loc
    for p in range(2):
        out["hand"][:, p] = _mask(loc == LOC_P0_HAND + p)
        out["table"][:, p] = _mask(loc == LOC_P0_BOARD + p)
    out["known"] = _mask(boards.hand_public)
    for i in range(boards.pile.shape[2]):  # bottom card first
        there = i < boards.pile_len
        pushed = out["pile"] << np.uint64(4) | (boards.pile[:, :, i] % 12).astype(np.uint64)
        out["pile"] = np.where(there, pushed, out["pile"])
    out["size"] = boards.pile_len
    out["turn"], out["drawn"], out["steps"] = boards.to_move, boards.draw_ptr, boards.step_count
    return out


def moves(packed, ids, actions):
    """Card, discard flag and draw source of each action."""
    slot, rest = np.divmod(actions, N_PLACE_TYPES * N_DRAW_SOURCES)
    board = packed[ids]
    held = board["hand"][np.arange(len(ids)), board["turn"]]
    cards = (held[:, None] & _BITS) > 0
    card = (np.cumsum(cards, 1) <= slot[:, None]).sum(1)
    return np.stack([card, rest // N_DRAW_SOURCES, rest % N_DRAW_SOURCES], 1)


# Strict playouts finish the round. Expert V5 values an unfinished one after 62 plies.
NATIVE_RULES = ("strict", "expert")
HORIZON = {"strict": 400, "expert": 62}


class Kernel:
    def __init__(self, path: Path):
        self.library = ctypes.CDLL(str(Path(path).resolve()))
        self.library.halving_run.restype = ctypes.c_long
        self.plies = 0

    pack = staticmethod(pack)

    def sums(self, packed, ids, actions, each, key, rule="strict"):
        """Margin sum of every entry after ``each`` playouts."""
        entries = np.zeros(len(ids), ENTRY)
        entries["board"] = ids
        move = moves(packed, ids, actions)
        entries["card"], entries["discard"], entries["source"] = move.T
        entries["first"] = np.cumsum(each) - each
        out = np.zeros(len(ids), np.int64)
        words = np.asarray(jax.random.key_data(key), np.uint64)
        self.plies += self.library.halving_run(
            packed.ctypes.data_as(ctypes.c_void_p),
            len(packed),
            entries.ctypes.data_as(ctypes.c_void_p),
            len(entries),
            ctypes.c_int64(int(each.sum())),
            ctypes.c_uint64(int(words[0]) << 32 | int(words[1])),
            NATIVE_RULES.index(rule),
            HORIZON[rule],
            out.ctypes.data_as(ctypes.c_void_p),
        )
        return out
