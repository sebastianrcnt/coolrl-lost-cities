"""Does the one-sided bonus pass with a failed pair repeat over training seeds 6-10?

Plan, fixed before training: docs/plans/one-sided-extra-seeds.md. Grading functions, banks
and thresholds come unchanged from scripts/one_sided_pairs.py. Run through
scripts/past/one_sided_extra.sh. Seeds trained on the RTX 3060 Ti decide the verdict. Seeds from
the RTX 3090 are listed apart.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import one_sided_pairs as osp

ARCHS = ("concat", "standard", "card", "mean", "others")
CLAIMED = ("card", "mean", "others")
PLANNED = (6, 7, 8, 9, 10)
FEW_OPENS = 1.0
GPU, OLD_GPU = "3060", "3090"


def catalog(root, seeds, six=None):
    """Finished checkpoints. Unfinished RTX 3090 jobs are listed, planned ones must exist."""
    jobs, missing = [], []
    sources = [(GPU, root, seeds)]
    if six:
        sources.append((OLD_GPU, six, range(1, 6)))
    for gpu, base, numbers in sources:
        for seed in numbers:
            for arch in ARCHS:
                folder = base / f"s{seed}-{arch}"
                if not (folder / "ready").exists():
                    if gpu == GPU:
                        raise FileNotFoundError(folder / "ready")
                    missing.append(folder.name)
                    continue
                jobs += [
                    dict(
                        id=f"g{gpu}-{arch}-s{seed}-{u}",
                        gpu=gpu,
                        model=arch,
                        seed=seed,
                        update=u,
                        base=base,
                        path=osp.state(folder / "run", u),
                    )
                    for u in osp.UPDATES
                ]
    return jobs, missing


def check_config(folder):
    """The settings shared with the six-way experiment."""
    lines = (folder / "config.log").read_text().splitlines()
    model = next(dict(x.split("=") for x in s.split()) for s in lines if s.startswith("model=0"))
    values = [float(model[k]) for k in ("gae_lambda", "learning_rate", "entropy_coef")]
    if not np.allclose(values, [0.6, 0.0003, 0.01]) or "gamma=1" not in lines:
        raise ValueError(folder)


def predict(root, v1, seeds, six):
    from scripts.past.six_arena import model

    _, inputs = osp.load_banks(root, v1)
    bank = osp.digest(inputs)
    folder = root / "pred"
    folder.mkdir(exist_ok=True)
    jobs, missing = catalog(root, seeds, six)
    for job in jobs:
        # Architecture, training seed and step are read back from the file itself.
        _, identity = model(job["base"] / f"s{job['seed']}", job["model"], job["update"])
        check_config(job["path"].parent)
        path = folder / f"{job['id']}.npz"
        if path.exists():
            with np.load(path) as old:
                if (old["identity"].item(), old["bank"].item()) != (identity, bank):
                    raise ValueError(f"Stale prediction {path}")
            continue
        p, loaded = osp.infer(inputs, job["path"])
        if loaded != identity:
            raise ValueError(f"Checkpoint changed while reading {job['path']}")
        osp.validate(p, inputs["mask"])
        partial = path.with_suffix(".partial")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, prob=p, identity=identity, bank=bank)
        partial.rename(path)
        print(job["id"], identity[:12], flush=True)
    print(len(jobs), "checkpoints. Not ready:", " ".join(missing) or "none")


def arena(root, seeds):
    """PPO1000 against V4 on the usual deals. Only used to mark collapsed runs."""
    import jax

    from scripts.pure_arena import DEALS, op, play, summarize
    from scripts.past.six_arena import model

    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    (root / "arena").mkdir(exist_ok=True)
    for seed in seeds:
        for arch in ARCHS:
            actor, sha = model(root / f"s{seed}", arch, 1000)
            ok, totals, margin = jax.device_get(play(actor, *bank, key, "v4"))
            if not ok or margin.shape != (2 * DEALS,):
                raise ValueError((seed, arch))
            row = dict(seed=seed, name=arch, opponent="v4", sha=sha, **summarize(totals, margin))
            text = json.dumps(row, allow_nan=False, default=lambda x: x.item())
            (root / f"arena/s{seed}-{arch}.json").write_text(text)
            print(seed, arch, row["win"], row["margin"], row["opens"], flush=True)


def repeat_verdict(events):
    """Planned rule for one architecture, from its count over five seeds."""
    return "repeated" if events >= 4 else "some" if events >= 2 else "withdrawn"


def verdict(counts):
    """Planned rule over {architecture: seeds with the event, smaller of the two banks}."""
    each = {arch: repeat_verdict(n) for arch, n in counts.items()}
    held = [each[arch] for arch in CLAIMED]
    if held.count("repeated") >= 2:
        overall = "support"
    elif held.count("withdrawn") >= 2:
        overall = "withdraw"
    else:
        overall = "partial"
    return dict(by_architecture=each, overall=overall)


def count_events(rows, name="bonus"):
    """Seeds per architecture and bank where one side passes and the pair fails."""
    out = {}
    for arch in ARCHS:
        out[arch] = {}
        for bank in osp.BANKS:
            here = [
                r
                for r in rows
                if (r["model"], r["bank"], r["type"], r["update"]) == (arch, bank, name, 1000)
            ]
            hit = [r for r in here if osp.flagged(r)]
            out[arch][bank] = dict(
                seeds=len(here),
                events=len(hit),
                event_seeds=[r["seed"] for r in hit],
                fixed=sum(r["stick_concept"] >= 0.5 for r in hit),
                one_sided_failed=[r["seed"] for r in here if r["concept"] < osp.THETA],
                pair_passed=[r["seed"] for r in here if r["pair"] >= osp.PHI],
            )
    return out


def opens(job):
    """V4 record of the same file, or None if it was not played."""
    base, seed, arch = job["base"], job["seed"], job["model"]
    path = (
        base / f"arena/s{seed}-{arch}.json"
        if job["gpu"] == GPU
        else base / f"s{seed}/arena/{arch}-v4-1000.json"
    )
    return json.loads(path.read_text()) if path.exists() else None


def score(root, v1, seeds, six, output):
    keys, inputs = osp.load_banks(root, v1)
    bank = osp.digest(inputs)
    held = keys.pop("stay")
    size = (len(inputs["mask"]) - len(held["mask"])) // 4
    jobs, missing = catalog(root, seeds, six)
    cells, stays, files = [], [], []
    for job in jobs:
        with np.load(root / "pred" / f"{job['id']}.npz") as pred:
            if pred["bank"].item() != bank:
                raise ValueError(f"Wrong bank for {job['id']}")
            p, identity = pred["prob"], pred["identity"].item()
        if osp.sha256(job["path"]) != identity:
            raise ValueError(f"Wrong checkpoint for {job['id']}")
        osp.validate(p, inputs["mask"])
        tag = {k: job[k] for k in ("id", "gpu", "model", "seed", "update")}
        for i, (name, cases) in enumerate(keys.items()):
            free, forced = p[2 * i * size :][:size], p[(2 * i + 1) * size :][:size]
            for kind, row, _ in osp.grade(cases, free, forced):
                cells.append(dict(**tag, bank=name, type=kind, event=osp.flagged(row), **row))
        for kind in osp.CONCEPT:
            pair = next(r for r in reversed(cells) if (r["bank"], r["type"]) == ("confirm", kind))
            stays.append(
                dict(**tag, type=kind, **osp.versus_switch(pair, osp.stay_row(held, p[4 * size :], kind)))
            )  # fmt: skip
        run = job["path"].parent
        folder = job["base"] / f"s{job['seed']}-{job['model']}"
        match = opens(job) if job["update"] == 1000 else None
        if match and match["sha"] != identity:
            raise ValueError(f"V4 match used another file: {job['id']}")
        start, end = (float((run / k).read_text()) for k in ("start", "end"))
        files.append(
            dict(
                **tag,
                sha256=identity,
                run_minutes=(end - start) / 60,
                exit=int((folder / "exit").read_text()),
                v4_win=match and match["win"],
                v4_margin=match and match["margin"],
                v4_opens=match and match["opens"],
                rarely_opens=match and match["opens"] < FEW_OPENS,
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for label, rows in (("cells", cells), ("stay", stays)):
            osp.write(
                output / f"s{seed}-{label}.csv",
                [r for r in rows if r["gpu"] == GPU and r["seed"] == seed],
            )
    osp.write(output / "checkpoints.csv", files)
    old = [r for r in cells if r["gpu"] == OLD_GPU]
    if old:
        osp.write(output / "gpu3090-cells.csv", old)
        osp.write(output / "gpu3090-stay.csv", [r for r in stays if r["gpu"] == OLD_GPU])
    summary = []
    chosen = ("concept", "flipped", "pair", "minimum", "same_action", "stick_concept", "shift")
    chosen += ("pair_minus_independent", "free_pair", "end_mass", "sampled_pair")
    moved = ("switch_correct_change", "switch_changed", "stay_pair", "stay_changed")
    moved += ("change_excess", "correct_change_excess")
    for source, metrics, extra in ((cells, chosen, ("bank",)), (stays, moved, ())):
        for r in osp.reduce_seeds(source, ("gpu", "model", "type", "update", *extra), metrics):
            summary.append(dict(r, bank=r.get("bank", "stay_vs_confirm")))
    head = ("gpu", "model", "type", "update", "bank")
    summary = [{k: r[k] for k in (*head, *(k for k in r if k not in head))} for r in summary]
    osp.write(output / "summary.csv", summary)
    events = []
    for gpu in dict.fromkeys(r["gpu"] for r in cells):
        for arch in ARCHS:
            for u in osp.UPDATES:
                for name in osp.CONCEPT:
                    for b in osp.BANKS:
                        here = [
                            r
                            for r in cells
                            if (r["gpu"], r["model"], r["update"], r["type"], r["bank"])
                            == (gpu, arch, u, name, b)
                        ]
                        if here:
                            hit = [r for r in here if r["event"]]
                            events.append(
                                dict(
                                    gpu=gpu, model=arch, update=u, type=name, bank=b,
                                    seeds=len(here),
                                    passed=sum(r["concept"] >= osp.THETA for r in here),
                                    events=len(hit),
                                    fixed=sum(r["stick_concept"] >= 0.5 for r in hit),
                                    pair_passed=sum(r["pair"] >= osp.PHI for r in here),
                                    event_seeds=" ".join(str(r["seed"]) for r in hit),
                                )
                            )  # fmt: skip
    osp.write(output / "events.csv", events)
    new = count_events([r for r in cells if r["gpu"] == GPU])
    smaller = {a: min(b["events"] for b in v.values()) for a, v in new.items()}
    result = dict(
        plan="docs/plans/one-sided-extra-seeds.md",
        thresholds=dict(one_sided=osp.THETA, pair=osp.PHI, rarely_opens=FEW_OPENS),
        input_digest=bank,
        seeds=list(seeds),
        complete=tuple(seeds) == PLANNED,
        bonus_events=new,
        verdict=verdict(smaller) if tuple(seeds) == PLANNED else None,
        rtx3090_not_ready=missing,
        rtx3090_bonus_events=count_events(old) if old else None,
    )
    (output / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("arena", "infer", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=PLANNED)
    parser.add_argument("--v1", type=Path, default=Path("runs/tmp/lc-v1/test"))
    parser.add_argument("--six", type=Path, help="job folder of the RTX 3090 experiment")
    args = parser.parse_args()
    if args.command == "arena":
        arena(args.root, args.seeds)
    elif args.command == "infer":
        predict(args.root, args.v1, args.seeds, args.six)
    else:
        score(args.root, args.v1, args.seeds, args.six, args.root / "report")


if __name__ == "__main__":
    main()
