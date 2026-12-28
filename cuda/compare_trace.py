"""Compare two CUDA PPO output traces in launch order."""

import argparse
import re
from itertools import zip_longest
from pathlib import Path


ROW = re.compile(r"\d+\t\d+\t-?\d+\t[\w.]+\t[0-9a-f]{16}\n")


def compare(left: Path, right: Path) -> int:
    count = 0
    with left.open() as a, right.open() as b:
        for count, (x, y) in enumerate(zip_longest(a, b), 1):
            if x is None or y is None:
                print(f"Trace length mismatch at row {count}")
                return 2
            if not ROW.fullmatch(x) or (x != y and not ROW.fullmatch(y)):
                print(f"Malformed trace at row {count}")
                return 2
            if x == y:
                continue
            first, second = x.split(), y.split()
            if first[:4] != second[:4]:
                print(f"Incompatible traces at row {count}: {x.strip()} vs {y.strip()}")
                return 2
            update, epoch, index, label, value = first
            unit = "turn" if epoch == "0" else "minibatch"
            print(
                f"First mismatch at row {count}: update={update} epoch={epoch} "
                f"{unit}={index} output={label} {value} vs {second[-1]}"
            )
            return 1
    if not count:
        print("Empty traces")
        return 2
    print(f"All {count} trace rows match.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    raise SystemExit(compare(args.left, args.right))
