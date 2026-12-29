"""Compare CUDA 13 native and tinygrad 0.15 CUDA C traces of the standard MLP."""

import argparse
from collections import Counter
import csv
from pathlib import Path


def summarize(folder, tiny):
    with (folder / "activity.tsv").open() as stream:
        rows = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda r: int(r["start_ns"]))
    # The tinygrad value head uses a reduction for its scalar output and dW.
    matrices = {"r_64_32_4_128_4", "r_512_32_3_8"}
    if tiny:
        matrices.update(
            p.stem for p in (folder / "ptx").glob("*.ptx") if b"mma.sync" in p.read_bytes()
        )

    times, calls = Counter(), Counter()
    first = last = int(rows[0]["start_ns"])
    phase = "rollout"
    for row in rows:
        name = row["name"]
        start, end = int(row["start_ns"]), int(row["end_ns"])
        if end < start or start <= 0:
            raise ValueError("Invalid CUPTI timestamps")
        if name in matrices or "gemm" in name or "gemvx" in name:
            group = "matrix"
        elif name.startswith("copy"):
            group = "copies"
        elif any(
            token in name
            for token in (
                "observe",
                "actP4Game",
                "store_values",
                "gaeP",
                "normalize",
                "gather",
                "cub17",
                "random_keys",
            )
        ):
            group = "environment and sampling"
        else:
            group = "other kernels"
        calls[group] += 1
        times[group] += end - start
        times["gaps"] += max(0, start - last)
        times["overlap adjustment"] -= max(0, min(end, last) - start)
        last = max(end, last)
        if "normalize" in name:
            times[phase] = last - first
            phase = "training"

    # Both paths have 289 actor/critic forward batches and 21 matrix calls
    # per training minibatch (8 forward, 8 weight gradients, 5 hidden gradients).
    if calls["matrix"] != 289 * 4 + 128 * 21 or phase != "training":
        raise ValueError(f"Unexpected kernel layout in {folder}, check profiler and model versions")
    times["span"] = last - first
    times["training"] = times["span"] - times["rollout"]
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("tinygrad", type=Path)
    args = parser.parse_args()
    native = summarize(args.native, False)
    tiny = summarize(args.tinygrad, True)
    print("category\tnative_ms\ttinygrad_ms\tdelta_ms")
    for key in native:
        print(
            f"{key}\t{native[key] / 1e6:.3f}\t{tiny[key] / 1e6:.3f}\t{(tiny[key] - native[key]) / 1e6:.3f}"
        )
