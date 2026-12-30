"""Local, deadline-limited paired seed queue. Run one worker per GPU from tmux."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")


@dataclass(frozen=True)
class Trial:
    name: str
    env: dict
    updates: int = 500
    # Seconds on a 3090 including duplicate training, excluding evaluation.
    seconds: int = 130


def pure(lam, g):
    return Trial(f"d{lam}-g{g}", dict(PURE_MLP=1, GAE_LAMBDAS=lam / 100, PPO_GAMMA=g / 1000))


def standard(name, **env):
    return Trial(name, env, 1000, 275)


def sets(name, kind=6, lam=0.6, weight=1):
    return Trial(
        name,
        dict(DEEP_SETS=kind, SETS_KERNEL="reference", GAE_LAMBDAS=lam, SETS_BONUS_WEIGHT=weight),
        500,
        {1: 210, 2: 1950, 3: 230, 4: 1950, 5: 280}.get(kind, 420),
    )


def suites():
    grid = {}
    for lam in (80, 60):
        grid[f"gamma{lam}"] = [
            pure(lam, g) for g in (1000, 990, 995, 999, 980, 1001, 1002, 1005, 1010, 950, 900)
        ]
    grid["gamma80"] += [
        Trial(mode, dict(PURE_MLP=1, GAE_LAMBDAS=0.8, META_LAMBDA=mode), 500, 155)
        for mode in ("global", "progress", "state")
    ]
    grid["flow"] = [sets(f"f{num}", lam=num / 100) for num in (60, 50, 40, 30, 20, 10, 0)]
    grid["entropy"] = [
        standard(f"entropy{i}", ENTROPY_COEFS=i / 1000) for i in (10, 0, 25, 50, 100, 200)
    ]
    grid["fine"] = [
        standard(f"std{i}", GAE_LAMBDAS=i / 1000) for i in (600, 550, 625, 650, 675, 850, 875)
    ]
    grid["card"] = [
        standard("plain", GAE_LAMBDAS=0.6),
        Trial("card", dict(CARD_HEAD=1, GAE_LAMBDAS=0.6), 1000, 370),
    ]
    grid["aux"] = [sets("f"), sets("aux", 8), sets("weighted", 8, weight=32)]
    grid["open"] = [
        standard("plain"),
        *(standard(f"penalty{i}", OPENING_PENALTIES=i / 100) for i in (25, 50, 100)),
        *(standard(f"limit{i}", OPENING_LIMITS=i) for i in (4, 3, 2, 1)),
    ]
    grid["sets"] = [sets(f"sets{i}", i) for i in (1, 2, 3, 4, 5, 6, 7)]
    grid["norm"] = [
        Trial(f"d1norm{i}", dict(BIDI="fused", BIDI_DEPTH=1, BIDI_NORM=i), 1000, 600)
        for i in (0, 1, 2)
    ]
    grid["shape"] = [
        Trial(
            f"d{d}w{w}ff{f}", dict(BIDI="fused", BIDI_DEPTH=d, BIDI_WIDTH=w, BIDI_FFN=f), 1000, sec
        )
        for d, w, f, sec in [
            (1, 64, 64, 600),
            (2, 64, 64, 1100),
            (2, 64, 128, 1350),
            (2, 128, 64, 1400),
        ]
    ]
    grid["depth"] = [
        Trial(f"d4norm{i}", dict(BIDI="fused", BIDI_DEPTH=4, BIDI_NORM=i), 1000, 2250)
        for i in (0, 2)
    ]
    return grid


def plan():
    grid = suites()
    # Keep the control and all treatments in a block on one GPU.
    for seed in (1, 2, 3, 4):
        for name in ("gamma80", "gamma60"):
            yield seed, name, grid[name]
        if seed <= 2:
            for name in ("flow", "entropy", "fine", "card", "aux"):
                yield seed, name, grid[name]
    for seed in (1, 2):
        for name in ("open", "sets", "norm"):
            yield seed, name, grid[name]
    for seed in (3, 4):
        for name in ("flow", "entropy", "fine", "card", "aux", "open", "sets", "norm"):
            yield seed, name, grid[name]
    for seed in range(1, 5):
        for name in ("shape", "depth"):
            yield seed, name, grid[name]
    # Shorter blocks for the remaining window.
    for seed in range(5, 41):
        yield seed, "edge", [pure(80, 1000), pure(80, 990)]
        yield seed, "meta", [pure(80, 1000), grid["gamma80"][-1]]

    for updates in (250, 100):
        for seed in range(5, 41):
            yield (
                seed,
                f"short{updates}",
                [
                    replace(pure(80, g), updates=updates, seconds=updates * 0.26)
                    for g in (1000, 990)
                ],
            )


def use_v5(suite):
    return suite.startswith("gamma") or suite in ("card", "aux", "edge", "meta")


def claim(root, gpu, remaining):
    factor = 1 if gpu == "3090" else 1.88
    for seed, suite, trials in plan():
        seconds = sum(t.seconds + (52 if use_v5(suite) else 3) for t in trials)
        if seconds * factor + 30 > remaining:
            continue
        group = root / f"{suite}-s{seed:02d}"
        try:
            group.mkdir()
        except FileExistsError:
            continue
        spec = dict(
            seed=seed, suite=suite, gpu=gpu, v5=use_v5(suite), trials=[asdict(t) for t in trials]
        )
        (group / "spec.json").write_text(json.dumps(spec, indent=2))
        return group, spec
    return None


def launch(args, log, env, end):
    token = uuid.uuid4().hex
    with log.open("w") as f:
        proc = subprocess.Popen(
            args,
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**os.environ, **{k: str(v) for k, v in env.items()}, "LC_RUN_TOKEN": token},
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=max(0, end - time.time() - 8))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            # Only this child can have the random label. Never stop the LAN service.
            os.killpg(proc.pid, signal.SIGTERM)
            ids = subprocess.check_output(
                ["docker", "ps", "-q", "--filter", f"label=lc.run={token}"], text=True
            ).split()
            if ids:
                subprocess.run(["docker", "stop", "-t", "2", *ids], check=False)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            return 124


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training(group, spec, end):
    for job in spec["trials"]:
        if time.time() >= end - 10:
            break
        log = group / (job["name"] + ".log")
        print(datetime.now(KST), group, job["name"], flush=True)
        rc = launch(
            ["bash", "cuda/run.sh", str(job["updates"]), str(spec["seed"])],
            log,
            dict(TRAIN_GPU=spec["gpu"], REPEAT=1, **job["env"]),
            end,
        )
        if rc == 124:
            break
        try:
            path = Path(log.read_text().splitlines()[0])
            if path.parent != Path("runs/tmp") or not path.name.startswith("cuda-"):
                raise ValueError("missing run directory")
            first = checksum(path / "state.bin")
            second = checksum(path / "repeat.bin")
            identical = first == second
            if "META_LAMBDA" in job["env"]:
                identical &= checksum(path / "state.bin.lambda.csv") == checksum(
                    path / "repeat.bin.lambda.csv"
                )
            if rc and (identical or rc != 1):
                raise RuntimeError(f"trainer exit {rc}")
            result = dict(
                **job, folder=str(path), sha=first, repeat_sha=second, identical=identical
            )
            with (group / "trained.jsonl").open("a") as f:
                print(json.dumps(result), file=f)
        except Exception:
            with (group / "errors.log").open("a") as f:
                traceback.print_exc(file=f)
    if not (group / "trained.jsonl").exists():
        raise RuntimeError(f"no completed model in {group}")
    rc = launch(
        ["bash", "scripts/pure_arena.sh", str(group)],
        group / "arena.log",
        dict(TRAIN_GPU=spec["gpu"], ARENA="seeds"),
        end,
    )
    if rc:
        raise RuntimeError(f"arena exit {rc}")
    completed = len((group / "trained.jsonl").read_text().splitlines())
    if completed != len(spec["trials"]) or (group / "errors.log").exists():
        raise RuntimeError(f"partial training in {group}")
    (group / "done").touch()


def collect(root):
    records = []
    for path in sorted(root.glob("*/arena/scores.jsonl")):
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if records:
        tmp = root / f"results-{os.getpid()}.tmp"
        with tmp.open("w") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        tmp.replace(root / "results.csv")
    return len(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("gpu", choices=["3090", "3060", "report"])
    p.add_argument("--until", required=False)
    args = p.parse_args()
    root = args.root
    if not root.resolve().is_relative_to(Path("runs/tmp").resolve()):
        p.error("use runs/tmp")
    root.mkdir(parents=True, exist_ok=True)
    if args.gpu == "report":
        print(collect(root), "scores")
        return
    if not args.until:
        p.error("--until YYYY-MM-DDTHH:MM in KST is required")
    end = datetime.strptime(args.until, "%Y-%m-%dT%H:%M").replace(tzinfo=KST).timestamp()
    lock = (root / f"{args.gpu}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while time.time() < end:
        batch = claim(root, args.gpu, end - time.time())
        if not batch:
            break
        group, spec = batch
        try:
            training(group, spec, end)
        except Exception:
            traceback.print_exc()
            time.sleep(3)
        collect(root)
    print("stopped", datetime.now(KST), flush=True)


if __name__ == "__main__":
    main()
