"""Evaluate fresh PPO1000 pairs using the frozen five-seed V4 arena."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import jax
import numpy as np

from scripts.past.gae_investment import arena, metrics
from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native

OLD = Path("docs/results/scratchpad/2026-12-29-gae-five/seeds.csv")
MEASURES = ("opens", "all_five", "win", "margin")
LAMBDAS = (50, 97)


def summarize(rows, seeds):
    if {(s, lam) for s in seeds for lam in LAMBDAS} != set(rows):
        raise ValueError("Incomplete seed pairs")
    summary = {}
    for lam in LAMBDAS:
        values = [rows[seed, lam] for seed in seeds]
        stats = {"n": len(values), "at_least_4_9": sum(int(x["opens"] >= 4.9) for x in values)}
        for key in MEASURES:
            x = [float(r[key]) for r in values]
            stats[key] = {"mean": mean(x), "sd": stdev(x)}
        summary[lam] = stats
    return summary


def fresh_decision(rows):
    summary = summarize(rows, range(6, 21))
    tests = {"all_high": summary[97]["at_least_4_9"] == 15}
    for key in ("opens", "win"):
        tests[key + "_more_variable"] = summary[50][key]["sd"] > summary[97][key]["sd"]
    return {"seeds_6_20": summary, "criteria": tests, "all_met": all(tests.values())}


def checkpoint(folder, seed, slot):
    fields = dict(
        x.split("=") for x in (folder / "config.log").read_text().splitlines()[slot].split()
    )
    if (
        int(fields["seed"]) != seed
        or int(fields["model"]) != slot
        or not np.allclose(
            [float(fields[k]) for k in ("gae_lambda", "learning_rate", "entropy_coef")],
            [LAMBDAS[slot] / 100, 0.0003, 0.01],
        )
    ):
        raise ValueError(fields)
    path = folder / f"state.bin.{slot}"
    with path.open("rb") as f:
        header = f.read(40)
    if header[:8] != b"LCPPO002" or int.from_bytes(header[32:36], "little") != seed:
        raise ValueError(path)
    net, t = load_native(path)
    if t != 128000:
        raise ValueError((path, t))
    return net


def main(root):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, 512)
    key = jax.random.PRNGKey(2026122702)
    rows = {}
    for seed in range(6, 21):
        folder, gpu = (root / f"done-{seed}").read_text().split()
        for slot, lam in enumerate(LAMBDAS):
            model = checkpoint(Path(folder), seed, slot)
            ok, a, b = jax.device_get(arena(model, None, *bank, key, "v4"))
            if not ok or a.shape != b.shape or len(a) != 1024:
                raise ValueError((seed, lam))
            scores = metrics(a, b)
            metrics(b, a)
            rows[seed, lam] = {"gpu": gpu, **{k: scores[k] for k in MEASURES}}
            np.savez(root / f"v4-{seed}-{lam}.npz", a=a, b=b)
            print(seed, lam, rows[seed, lam])
    result = fresh_decision(rows)
    print(result)
    with OLD.open() as src:
        for r in csv.DictReader(src):
            seed, lam = int(r["seed"]), int(r["lam"])
            if r["update"] == "1000" and r["opponent"] == "v4" and lam in LAMBDAS:
                if not 1 <= seed <= 5:
                    raise ValueError(seed)
                rows[seed, lam] = {
                    "gpu": "3060" if seed <= 3 else "3090",
                    **{k: float(r[k]) for k in MEASURES},
                }
    result["seeds_1_20"] = summarize(rows, range(1, 21))
    with (root / "ppo1000.csv").open("w") as out:
        writer = csv.DictWriter(
            out, fieldnames=["seed", "lam", "gpu", *MEASURES], lineterminator="\n"
        )
        writer.writeheader()
        for (seed, lam), data in sorted(rows.items()):
            writer.writerow(dict(seed=seed, lam=lam, **data))
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
