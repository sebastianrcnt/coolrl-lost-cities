"""Check trace pairing and per-seat accounting without a GPU."""

import numpy as np
import pytest

from scripts.flat_rollout import RECORD, read, summarize


def test_discard_only_trace(tmp_path):
    records = np.zeros(32, dtype=RECORD)
    records["decks"] = np.arange(60)
    records["moves"] = -1
    records["moves"][:, :132] = 6  # discard first card, draw stock
    records["n"] = 132
    records["ranks"][:, 0] = 66
    path = tmp_path / "arena.bin"
    records.tofile(path)
    rows = summarize("top1", read(path))
    assert [r["seat"] for r in rows] == [0, 1] * 16
    assert all(r["score"] == r["opp_score"] == 0 and r["turns"] == 66 for r in rows)
    records["margin"][1] = 1
    records.tofile(path)
    with pytest.raises(AssertionError):
        summarize("top1", read(path))
    records["coins"][1, 0] = 1
    records.tofile(path)
    with pytest.raises(AssertionError):
        read(path)
