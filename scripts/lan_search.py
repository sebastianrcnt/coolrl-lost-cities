"""Public-view protocol for the on-demand F CUDA worker."""

import hashlib
import math
import os
import select
import struct
import subprocess
import threading
from pathlib import Path

IMAGE = "nvidia/cuda:13.0.1-devel-ubuntu24.04"


def pack_view(data):
    """Seat zero is always the mover. Zero locations pool stock and unknown hand."""
    if not isinstance(data, dict):
        raise ValueError("view")
    loc, public, piles = data["loc"], data["public"], data["piles"]
    round_id, steps, ptr, carry = (data[k] for k in ("round", "steps", "ptr", "carry"))
    if not all(type(v) is int for v in (round_id, steps, ptr, carry)):
        raise ValueError("header")
    if not (
        0 <= round_id < 3 and 16 <= ptr < 60 and ptr - 16 <= steps < 400 and abs(carry) <= 4000
    ):
        raise ValueError("clock")
    if not (
        isinstance(loc, list)
        and len(loc) == 60
        and all(type(x) is int and 0 <= x <= 5 for x in loc)
        and loc.count(1) == 8
        and loc.count(2) <= 8
        and loc.count(0) == 60 - ptr + 8 - loc.count(2)
    ):
        raise ValueError("cards")
    if not (
        isinstance(public, list)
        and len(public) == 60
        and all(
            type(p) is bool and (not p or location in (1, 2)) and (location != 2 or p)
            for p, location in zip(public, loc, strict=True)
        )
    ):
        raise ValueError("visibility")
    if not isinstance(piles, list) or len(piles) != 5:
        raise ValueError("piles")
    cards = []
    for c, pile in enumerate(piles):
        if not isinstance(pile, list) or any(type(i) is not int or i // 12 != c for i in pile):
            raise ValueError("pile")
        cards.extend(pile)
    if sorted(cards) != [i for i, location in enumerate(loc) if location == 5]:
        raise ValueError("discards")
    body = bytes(loc + public + cards)
    # Stable on refresh, with no dependency on the deal seed.
    key = int.from_bytes(hashlib.sha256(body).digest()[:4], "little") % 3495
    return struct.pack(
        "<185i",
        round_id,
        steps,
        ptr,
        carry,
        key,
        *loc,
        *public,
        *cards,
        *([-1] * (60 - len(cards))),
    )


def parse_reply(line: bytes):
    """action worlds, then four (candidate, probability, mean total margin)."""
    fields = line.split()
    try:
        if len(fields) != 14:
            raise ValueError
        action, worlds = int(fields[0]), int(fields[1])
        candidates = []
        for i in range(2, 14, 3):
            move, p, margin = int(fields[i]), float(fields[i + 1]), float(fields[i + 2])
            if not (0 <= move < 96 and 0 <= p <= 1.001 and math.isfinite(margin)):
                raise ValueError
            candidates.append(dict(action=move, p=p, margin=margin if worlds else None))
        if action not in [c["action"] for c in candidates]:
            raise ValueError
    except ValueError as exc:
        raise RuntimeError("invalid CUDA reply") from exc
    return action, worlds, candidates


class Search:
    def __init__(self, binary: Path, checkpoint: Path, gpu: str):
        self.command = [
            "/usr/bin/docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--read-only",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--gpus",
            f"device={gpu}",
            "-v",
            f"{binary.resolve(strict=True)}:/worker:ro",
            "-v",
            f"{checkpoint.resolve(strict=True)}:/model:ro",
            "--entrypoint",
            "/worker",
            IMAGE,
            "/model",
        ]
        self.lock = threading.Lock()
        self.worker = None
        self.timer = None

    def _stop(self):
        if self.worker is not None:
            self.worker.stdin.close()
            try:
                self.worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.worker.stdout.close()
            self.worker = None

    def close(self):
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
            self._stop()

    def __call__(self, data):
        view = pack_view(data)
        with self.lock:
            if self.timer is not None:
                self.timer.cancel()
            try:
                if self.worker is None or self.worker.poll() is not None:
                    self._stop()
                    self.worker = subprocess.Popen(
                        self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
                    )
                if self.worker.stdin.write(view) != len(view):
                    raise RuntimeError("incomplete query")
                if not select.select([self.worker.stdout], [], [], 10)[0]:
                    raise RuntimeError("CUDA timeout")
                action, worlds, candidates = parse_reply(self.worker.stdout.readline(512))
                if worlds != (512 if data["ptr"] >= 50 else 0):
                    raise RuntimeError("unexpected CUDA policy")
                self.timer = threading.Timer(90, self.close)
                self.timer.daemon = True
                self.timer.start()
                return dict(action=action, worlds=worlds, candidates=candidates)
            except (OSError, RuntimeError):
                self._stop()
                raise
