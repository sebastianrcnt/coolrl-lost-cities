"""CUPTI stage accounting without requiring a GPU in pytest."""

import pytest

from profile_sets import diagnostics, profile, timing


def test_diagnostics(tmp_path):
    log = tmp_path / "reference.check"
    log.write_text(
        "runs/tmp/example\nreference max_logit=1e-6 top1_changed=0/512\n"
        "ReLU layer=4 crossings=1 max_abs=1.8e-7\naligned_max_grad=1.1e-6\n"
    )
    row = diagnostics(log, "reference")
    assert row["aligned_max_grad"] == "1.1e-6" and row["top1_changed"] == "0/512"
    with pytest.raises(ValueError):
        diagnostics(log, "fast")


def test_profile_phase_boundaries(tmp_path):
    names = [
        "_ZN4sets4pack",
        "sets_mark_decode",
        "gemm",
        "sets_mark_readout",
        "_ZN4sets7combine",
        "sets_mark_end_forward",
    ]
    backward = [
        "_ZN4sets9uncombine",
        "sets_mark_decode_grad",
        "gemm",
        "sets_mark_color_grad",
        "gemm",
        "sets_mark_end_backward",
    ]
    events = names * 256 + ["normalize"] + (names + backward) * 128
    path = tmp_path / "activity.tsv"
    lines = ["start_ns\tend_ns\tname\n"] + [
        f"{i * 1000000}\t{(i + 1) * 1000000}\t{name}\n" for i, name in enumerate(events)
    ]
    path.write_text("".join(lines))
    times, _ = profile(path)
    assert times["encoder"] == times["decoder"] == times["readout"] == 512
    assert times["training"] == 769 and times["rollout"] == 768
    path.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="end_backward"):
        profile(path)


def test_replay_timing(tmp_path):
    schedule = "".join(
        f"update={i + 501} steps=1 seconds={v}\n" for i, v in enumerate([5, 4, 3, 2, 0.1, 0.2])
    )
    (tmp_path / "run.log").write_text(schedule * 2)
    for f in ["state.bin", "repeat.bin"]:
        (tmp_path / f).write_bytes(b"same")
    result = timing(tmp_path)
    assert result["samples"] == 4 and result["median_ms"] == 150
    (tmp_path / "repeat.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="mismatch"):
        timing(tmp_path)
