"""Check trace pairing and per-seat accounting without a GPU."""

import numpy as np
import pytest

from scripts.flat_rollout import RECORD, diagnostics, read, summarize, world_count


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
    late = summarize("search", read(path), stock=1)
    assert [r["searched"] for r in late] == [0, 3] * 16
    assert [r["searched"] for r in summarize("search", read(path), stock=3)] == [3, 6] * 16
    records["margin"][1] = 1
    records.tofile(path)
    with pytest.raises(AssertionError):
        summarize("top1", read(path))
    records["coins"][1, 0] = 1
    records.tofile(path)
    with pytest.raises(AssertionError):
        read(path)


@pytest.mark.parametrize("worlds", [32, 128, 512])
def test_split_diagnostic_per_world(tmp_path, worlds):
    if worlds != 32:
        (tmp_path / "worlds").write_text(str(worlds))
    assert world_count(tmp_path) == worlds
    records = np.zeros(1, dtype=RECORD)
    records["ranks"][0, 0] = 4
    records["agree"] = 2
    records["fit"] = 4 * (worlds // 2) * 3
    records["held"] = -4 * (worlds // 2)
    d = diagnostics(dict(ranks=records["ranks"], diag=records), worlds)
    assert (d["fit"], d["held"], d["agree"]) == (3, -1, 0.5)


def test_negative_round_counts_toward_match_score(tmp_path):
    records = np.zeros(32, dtype=RECORD)
    records["decks"] = np.arange(60)
    records["moves"] = -1
    records["moves"][:, :132] = 6
    records["moves"][:, 0] = 0  # Seat 0 opens with an investment and never adds a number.
    records["n"] = 132
    records["ranks"][:, 0] = 66
    records["total"][::2, 1] = 1
    records["total"][::2, 3] = 1
    records["total"][::2, 7] = 1
    records["total"][::2, 10] = -40
    records["margin"][::2] = -40
    records["margin"][1::2] = 40
    path = tmp_path / "negative.bin"
    records.tofile(path)
    rows = summarize("top1", read(path))
    assert rows[0]["score"] == rows[1]["opp_score"] == -40
