"""Compare equal-work sweeps produced by bench_batch.sh."""

import argparse
from pathlib import Path


def summarize(root: Path, size: int):
    wall = steady = 0.0
    memory = count = 0
    for seed in range(0, 8, size):
        prefix = root / f"{size}-{seed}"
        wall += float(prefix.with_suffix(".end").read_text()) - float(
            prefix.with_suffix(".start").read_text()
        )
        config = prefix.with_suffix(".config").read_text().splitlines()
        usage = next(line for line in config if "used_mib=" in line)
        memory = max(memory, int(usage.split("used_mib=")[1]))
        # Updates share a single timer across models. Read it once.
        for line in prefix.with_suffix(".log").read_text().splitlines():
            row = dict(item.split("=") for item in line.split())
            if int(row.get("model", 0)) == 0 and int(row["update"]) > 2:
                steady += float(row["seconds"])
                count += size
    return wall, count * 131072 / steady, memory, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    base_wall, base_rate, _, expected = summarize(root, 1)
    print("models  wall_s  speedup  actions/s  throughput_ratio  used_MiB")
    for size in (1, 2, 4, 8):
        wall, rate, memory, count = summarize(root, size)
        if count != expected:
            raise ValueError(f"Unequal work for batch size {size}")
        print(
            f"{size:6} {wall:7.3f} {base_wall / wall:8.3f} {rate:10.0f}"
            f" {rate / base_rate:17.3f} {memory:9}"
        )


if __name__ == "__main__":
    main()
