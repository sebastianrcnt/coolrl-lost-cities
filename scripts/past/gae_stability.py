"""Fixed V4 evaluation and preregistered stability test for lambda 0.60."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import jax
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native
from scripts.past.gae_investment import arena, metrics
from scripts.past.gae_pairs import MEASURES, OLD

BASE = Path("docs/results/scratchpad/2026-12-29-gae-pairs/ppo1000.csv")
FRESH = range(6, 21)


def describe(rows):
    stats = {"n": len(rows), "below_half": sorted(s for s, r in rows.items() if r["win"] < 0.5)}
    for k in MEASURES:
        x = [float(r[k]) for r in rows.values()]
        stats[k] = {"mean": mean(x), "sd": stdev(x), "min": min(x), "max": max(x)}
    return stats


def decide(rows, baseline):
    if set(rows) != set(FRESH) or set(baseline) != set(FRESH):
        raise ValueError("Require exactly seeds 6 through 20 in each group")
    current, ref = describe(rows), describe(baseline)
    criteria = {"every_win_rate_at_least_half": not current["below_half"]}
    for k in ("opens", "win"):
        criteria[k + "_sd_lower"] = current[k]["sd"] < ref[k]["sd"]
    return {
        "seeds_6_20": {"0.60": current, "0.50": ref},
        "criteria": criteria,
        "support": all(criteria.values()),
    }


def main(root):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, 512)
    key = jax.random.PRNGKey(2026122702)
    with BASE.open() as f:
        ref = {
            int(r["seed"]): {"gpu": r["gpu"], **{k: float(r[k]) for k in MEASURES}}
            for r in csv.DictReader(f)
            if int(r["seed"]) in FRESH and r["lam"] == "50"
        }
    rows = {}
    for s in FRESH:
        folder, gpu = (root / f"done-{s}").read_text().split()
        config = (Path(folder) / "config.log").read_text().splitlines()[0]
        fields = dict(item.split("=") for item in config.split())
        if (
            gpu != ref[s]["gpu"]
            or int(fields["seed"]) != s
            or not np.allclose(
                [float(fields[k]) for k in ("gae_lambda", "learning_rate", "entropy_coef")],
                [0.60, 0.0003, 0.01],
            )
        ):
            raise ValueError((s, gpu, config))
        path = Path(folder) / "state.bin"
        with path.open("rb") as f:
            header = f.read(40)
        net, step = load_native(path)
        if (
            header[:8] != b"LCPPO002"
            or int.from_bytes(header[32:36], "little") != s
            or step != 128000
        ):
            raise ValueError(path)
        ok, a, b = jax.device_get(arena(net, None, *bank, key, "v4"))
        if not ok or a.shape != b.shape or len(a) != 1024:
            raise ValueError(s)
        score = metrics(a, b)
        metrics(b, a)
        rows[s] = {"gpu": gpu, **{k: float(score[k]) for k in MEASURES}}
        np.savez(root / f"v4-{s}.npz", a=a, b=b)
    result = decide(rows, ref)
    print(json.dumps(result), flush=True)
    with OLD.open() as f:
        for r in csv.DictReader(f):
            if (r["lam"], r["update"], r["opponent"]) == ("60", "1000", "v4"):
                s = int(r["seed"])
                if s not in range(1, 6) or s in rows:
                    raise ValueError(s)
                rows[s] = {
                    "gpu": "3060" if s <= 3 else "3090",
                    **{k: float(r[k]) for k in MEASURES},
                }
    if len(rows) != 20:
        raise ValueError("Missing prior seeds")
    result["seeds_1_20"] = describe(rows)
    with (root / "ppo1000.csv").open("w") as out:
        writer = csv.DictWriter(
            out, fieldnames=["seed", "lam", "gpu", *MEASURES], lineterminator="\n"
        )
        writer.writeheader()
        for s, r in sorted(rows.items()):
            writer.writerow(dict(seed=s, lam=60, **r))
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
