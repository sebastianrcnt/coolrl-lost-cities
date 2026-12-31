"""Export compact per-condition tables and a standalone HTML report.

Run with the output directory of finish_suite and the destination directory.
Only aggregate statistics, checkpoint hashes and evaluation settings are kept.
"""

import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from finish_suite import HEADS, UPDATES
from summarize_finish import ci

from lost_cities_jax.match_obs import MATCH_CRITIC_OBS_DIM, MATCH_OBS_DIM


def read(root, key):
    with (root / f"{key}.csv").open() as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    if isinstance(value, str):
        try:
            return int(value) if value.isdigit() else float(f"{float(value):.9g}")
        except ValueError:
            return value
    if isinstance(value, (np.floating, float)):
        return float(f"{value:.9g}")
    return int(value)


def save(dest, key, rows):
    records = [{k: fmt(v) for k, v in row.items()} for row in rows]
    assert records
    with (dest / f"{key}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return records


def first_loss(file):
    by_step = {}
    for line in file.read_text().splitlines():
        if line.startswith("update="):
            data = dict(item.split("=") for item in line.split())
            step = int(data["update"])
            if by_step.setdefault(step, data["last_loss"]) != data["last_loss"]:
                return step
    return ""


def weights(width, out):
    return (width + 1) * 512 + 2 * 513 * 512 + 513 * out


def differences(a, b):
    assert len(a) == len(b) and a[:44] == b[:44] and a.startswith(b"LCPPO002")
    params = struct.unpack_from("<I", a, 8)[0]
    actor = weights(MATCH_OBS_DIM, 96)
    critic = weights(MATCH_CRITIC_OBS_DIM, 1)
    end = 44 + params * 12
    u, v = [np.frombuffer(x, dtype="<u4", count=params * 3, offset=44) for x in (a, b)]
    neq = u != v
    out = dict(
        identical=int(a == b),
        actor_diff=neq[:actor].sum(),
        head_diff=neq[actor + critic : params].sum(),
        critic_diff=neq[actor : actor + critic].sum(),
        adam_diff=neq[params:].sum(),
        resume_diff=int(a[end:] != b[end:]),
    )
    assert bool(out["identical"]) == (not any(list(out.values())[1:]))
    return out


def checkpoints(root, seeds):
    for seed in seeds:
        for head in HEADS:
            base = root / f"h{head}s{seed}"
            path = Path(base.with_suffix(".output").read_text().strip())
            loss = first_loss(base.with_suffix(".log"))
            for update in UPDATES:
                end = "" if update == 1500 else f".update{update}"
                a, b = [(path / f"{name}.bin{end}").read_bytes() for name in ("state", "repeat")]
                assert struct.unpack_from("<I", a, 40)[0] == update * 128
                yield dict(
                    seed=seed,
                    head=head,
                    update=update,
                    folder=path.name,
                    first_logged_loss_difference=loss,
                    **differences(a, b),
                    sha256=hashlib.sha256(a).hexdigest(),
                    repeat_sha256=hashlib.sha256(b).hexdigest(),
                )


def matches(folder, name, rival, reps):
    scores = []
    for rep in range(reps):
        with np.load(folder / f"{name}-vs-{rival}-raw-{rep:03d}.npz") as record:
            scores.append(record["margin"])
    return np.array(scores, dtype=float)


def compare(root, seed, checks):
    key = f"games{seed}"
    cfg = json.loads((root / f"{key}.json").read_text())
    scores = read(root, key)
    changed = {
        row["head"]
        for row in checks
        if row["seed"] == seed and row["update"] == 1500 and not row["identical"]
    }
    for head in HEADS:
        for u in UPDATES:
            name = f"h{head}u{u}"
            v4 = next(r for r in scores if r["name"] == name and r["opponent"] == "v4")
            a = matches(root / key, name, "v4", cfg["reps"])
            b = matches(root / key, f"h0u{u}", "v4", cfg["reps"])
            assert a.size == int(v4["n"]) and np.isclose(a.mean(), float(v4["margin"]))
            diff = a - b
            win = 100 * ((a > 0).astype(float) - (b > 0))
            repeat = dict(repeat_games="", repeat_delta="", repeat_win_delta="")
            if head in changed and u == 1500:
                r = matches(root / f"repeat{seed}", f"r{head}", "v4", cfg["reps"])
                repeat = dict(
                    repeat_games=(a != r).sum(),
                    repeat_delta=(r - a).mean(),
                    repeat_win_delta=100 * ((r > 0).mean() - (a > 0).mean()),
                )
            yield dict(
                seed=seed,
                head=head,
                update=u,
                n=a.size,
                win=v4["win"],
                margin=v4["margin"],
                opens=v4["opens"],
                error_at_end=v4["error_at_end"],
                gain=v4["gain"],
                vs_mlp=diff.mean(),
                vs_mlp_ci=ci(diff),
                win_vs_mlp=win.mean(),
                win_vs_mlp_ci=ci(win),
                **repeat,
            )


def collect(root, dest, seeds):
    dest.mkdir(parents=True, exist_ok=True)
    data = {}
    checks = save(dest, "checkpoints", checkpoints(root, seeds))
    data["train"] = save(dest, "train", (r for s in seeds for r in compare(root, s, checks)))
    for table in ("games", "views", "witness", "switch", "caps", "race"):
        records = []
        for s in seeds:
            for row in read(root, f"{table}{s}"):
                if table == "views" and (
                    row["subset"] not in ("k4", "all", "choice") or row["model"][0] != "h"
                ):
                    continue
                records.append({"training_seed": s, **row})
        rows = save(dest, f"seed_{table}", records)
        if table == "caps":
            data["caps"] = rows
        if table == "race":
            data["seed_race"] = [r for r in rows if r["ordinal"] == 1]
        if table == "views":
            data["k4"] = [
                r
                for r in rows
                if r["subset"] == "k4"
                and r["remaining"] == 1
                and r["source"] == r["opponent"] == "c65"
            ]
    for suffix in ("", "_steps", "_six"):
        save(
            dest,
            f"seed_invest{suffix}",
            (
                {"training_seed": s, **row}
                for s in seeds
                for row in read(root, f"invest{s}{suffix}")
                if row["name"].startswith("h")
            ),
        )
    for table in (
        "delay",
        "duel",
        "race",
        "solvent",
        "invest",
        "invest_steps",
        "invest_six",
        "bill",
        "review",
        "exposure",
        "hold",
        "two",
        "contrast",
        "confirm",
        "witness",
        "switch",
        "fork",
        "window",
        "fixed",
        "mix",
    ):
        records = read(root, table)
        if table == "fixed":
            records = [r for r in records if r["subset"] in ("k4", "all", "choice")]
        rows = save(dest, table, records)
        if table in ("switch", "confirm", "fork", "invest", "invest_steps", "invest_six", "duel"):
            data[table] = rows
    settings = {}
    for name in (
        "hold",
        "progress",
        "later",
        "review",
        "window",
        "confirm",
        "mix",
        "fixed",
        "bill",
        "delay",
        "duel",
        "race",
        "solvent",
    ):
        settings[name] = json.loads((root / f"{name}.json").read_text())
    for s in seeds:
        for prefix in ("games", "views", "repeat", "stress", "caps", "race"):
            name = f"{prefix}{s}"
            settings[name] = json.loads((root / f"{name}.json").read_text())
    (dest / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()
    data = collect(args.root, args.dest, range(1, args.seeds + 1))
    template = Path(__file__).with_suffix(".html").read_text()
    (args.dest / "index.html").write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    )
