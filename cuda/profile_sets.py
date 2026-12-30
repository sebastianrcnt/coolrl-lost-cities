"""Attribute one serialized CUDA Deep Sets update by graph stage and time warm runs."""

import csv
import filecmp
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

STAGES = {
    "decode": "decoder",
    "readout": "readout",
    "end_forward": "other",
    "decode_grad": "decoder",
    "color_grad": "encoder",
    "end_backward": "other",
}


def profile(trace):
    with trace.open() as stream:
        events = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda x: int(x["start_ns"]))
    counts = Counter()
    times = Counter()
    kernels = Counter()
    stage = "other"
    phase = "rollout"
    for e in events:
        name = e["name"]
        elapsed = (int(e["end_ns"]) - int(e["start_ns"])) / 1e6
        if elapsed < 0:
            raise ValueError("Negative duration")
        marker = re.search(r"sets_mark_([a-z_]+)", name)
        if marker:
            key = marker[1]
            counts[key] += 1
            stage = STAGES[key]
            continue
        if "4sets4pack" in name or "sets::pack" in name:
            stage = "encoder"
        if "4sets9uncombine" in name or "sets::uncombine" in name:
            stage = "readout"
        if "normalize" in name and "gemm" not in name:
            phase = "training"
        times[phase] += elapsed
        times[stage] += elapsed
        kernels[stage, name] += elapsed
    for mark in STAGES:
        expected = 384 if mark in ("decode", "readout", "end_forward") else 128
        if counts[mark] != expected:
            raise ValueError(f"{trace}: {mark} expected {expected}, found {counts[mark]}")
    if not times["training"] or not times["encoder"]:
        raise ValueError(f"Missing phase in {trace}")
    times["span"] = (int(events[-1]["end_ns"]) - int(events[0]["start_ns"])) / 1e6
    return {k: round(v, 3) for k, v in times.items()}, kernels


def timing(folder):
    lines = (folder / "run.log").read_text()
    runs = re.findall(r"^update=(\d+) .*?seconds=([.\d]+)", lines, re.M)
    n = len(runs) // 2
    if n < 6 or len(runs) != 2 * n or [i for i, _ in runs[:n]] != [i for i, _ in runs[n:]]:
        raise ValueError(f"Expected two identical schedules in {folder}")
    if not filecmp.cmp(folder / "state.bin", folder / "repeat.bin", shallow=False):
        raise ValueError(f"Replay mismatch in {folder}")
    # Skip capture (1), warm-up (2), CUPTI (3) and the following update.
    ms = [1000 * float(t) for i, (_, t) in enumerate(runs) if i % n >= 4]
    return dict(
        samples=len(ms),
        median_ms=round(statistics.median(ms), 3),
        min_ms=round(min(ms), 3),
        max_ms=round(max(ms), 3),
    )


def diagnostics(path, mode):
    """Read the logit and VJP diagnostics, including any FP32 gate alignment."""
    lines = path.read_text().splitlines()
    (summary,) = [line for line in lines if line.startswith(f"{mode} max_logit=")]
    metrics = dict(item.split("=") for item in summary.split()[1:])
    metrics["aligned_max_grad"] = next(
        (line.split("=")[1] for line in lines if line.startswith("aligned_max_grad=")), ""
    )
    return dict(mode=mode, **metrics)


def main(root):
    rows = []
    checks = []
    with (root / "kernels.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode", "stage", "kernel", "ms"])
        for mode in ("reference", "split", "bf16", "fast"):
            log = root / f"{mode}.log"
            if not log.exists():
                continue
            run = Path(log.read_text().splitlines()[0])
            stages, kernels = profile(run / "activity.tsv")
            for (stage, name), ms in kernels.most_common():
                writer.writerow([mode, stage, name, round(ms, 5)])
            row = dict(mode=mode, **timing(run), **stages)
            row["speedup"] = round(rows[0]["median_ms"] / row["median_ms"], 3) if rows else 1.0
            rows.append(row)
            print(row)
            check = root / f"{mode}.check"
            if check.exists():
                checks.append(diagnostics(check, mode))
    for name, data in (("profile", rows), ("diagnostics", checks)):
        if data:
            with (root / f"{name}.csv").open("w") as f:
                table = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
                table.writeheader()
                table.writerows(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
