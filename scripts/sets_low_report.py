"""Consolidate matched F evaluations for the low-lambda sweep."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

from scripts.pure_arena import op, summarize


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(folder, baseline, out):
    out.mkdir(parents=True, exist_ok=True)
    checkpoints, probes, main_rows = [], [], []
    with np.load(baseline / "arena/v4-sets.npz") as ref:
        reference = (ref["margin"] > 0).astype(float)
    for label in ("00", "10", "20", "30", "40", "50", "60"):
        experiment = folder / label
        train = baseline if label == "60" else (experiment / "sets.bin").resolve().parent
        config = (train / "config.log").read_text()
        assert "deep_sets=6 " in config and "seed=0 " in config
        actual = float(config.split("gae_lambda=")[1].split()[0])
        np.testing.assert_allclose(actual, int(label) / 100)
        gpu = "3090" if label in ("00", "20", "40", "50") else "3060Ti"
        key = dict(gae_lambda=int(label) / 100, gpu=gpu)
        for update, suffix in [(250, ".update250"), (500, "")]:
            sha, repeat = [digest(train / f"{p}.bin{suffix}") for p in ("state", "repeat")]
            checkpoints.append(
                dict(
                    **key, update=update, sha256=sha, repeat_sha256=repeat, identical=sha == repeat
                )
            )
            runs = {"state": sha}
            if update == 500 and sha != repeat:
                runs["repeat"] = repeat
            for run, expected in runs.items():
                small = read(experiment / f"{run}.bin{suffix}.csv")
                assert [r["opponent"] for r in small] == ["v4", "self"]
                for row in small:
                    assert row["sha256"] == expected and int(row["update"]) == update
                    probes.append({**key, "run": run, **row})
        arena = (baseline if label == "60" else experiment) / "arena"
        (recorded,) = read(arena / "v4.csv")
        assert recorded["sha256"] == sha
        with np.load(arena / "v4-sets.npz") as data:
            stats = summarize(data["total"], data["margin"])
            wins = (data["margin"] > 0).astype(float)
            assert len(wins) == 8192
            change, half = op.paired_estimate(wins - reference)
            for field, value in stats.items():
                if value is None:
                    assert recorded[field] == ""
                else:
                    np.testing.assert_allclose(float(recorded[field]), value)
        main_rows.append(dict(**key, sha256=sha, **stats, delta_vs_060=change, delta_half95=half))
    write(out / "v4.csv", main_rows)
    write(out / "probe.csv", probes)
    write(out / "checkpoints.csv", checkpoints)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
