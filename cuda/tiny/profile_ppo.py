"""Trace update 3 of the seed-0 benchmark. Run via PROFILE_PPO=1."""

import ctypes as ct
import csv
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tinygrad import Device
from tinygrad.runtime.ops_cuda import CUDADevice
from train import Runner


def summarize(out):
    times, counts = Counter(), Counter()
    with (out / "activity.tsv").open() as trace:
        for row in csv.DictReader(trace, delimiter="\t"):
            name = row["name"]
            times[name] += int(row["end_ns"]) - int(row["start_ns"])
            counts[name] += 1
    if not times:
        raise RuntimeError("No CUPTI activities recorded")
    with (out / "kernels.tsv").open("w") as summary:
        print("time_ms\tcalls\tname", file=summary)
        for name, ns in times.most_common():
            print(f"{ns / 1e6:.6f}\t{counts[name]}\t{name}", file=summary)


def main():
    out = Path("/out")
    tracer = ct.CDLL(str(out / "activity.so"))
    tracer.begin_trace.restype = tracer.end_trace.restype = None
    load = CUDADevice.function
    ptx = out / "ptx"
    ptx.mkdir()

    def capture(device, lib, name):
        # Keep a representative PTX listing per name. Several kernels may
        # share a shape-derived name even when their epilogues differ.
        (ptx / f"{name}.ptx").write_bytes(lib)
        return load(device, lib, name)

    with patch.object(CUDADevice, "function", capture):
        runner = Runner(out / "bridge.so", 0, 0.60, None)
        runner.train()
        runner.train()
        Device["CUDA"].synchronize()
        tracer.begin_trace()
        runner.train()
        Device["CUDA"].synchronize()
        tracer.end_trace()
        runner.save(out / "state.bin")
        summarize(out)


if __name__ == "__main__":
    main()
