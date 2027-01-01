"""Evaluate the first run of each six-architecture training pair."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.card_head import CardActor
from lost_cities_jax.deep_sets import VARIANTS, SetsActor
from lost_cities_jax.native import load_native
from scripts.pure_arena import DEALS, op, play, summarize
from scripts.past.seed_arena import training_seed

NAMES = ("pure", "standard", "card", "mean", "concat", "others")
UPDATES = (1000, 500, 250)


def model(group, name, update):
    seed = int(group.name[1:])
    job = group.parent / f"s{seed}-{name}"
    folder = job / "run"
    if not (job / "ready").exists() or training_seed(folder / "config.log") != seed:
        raise ValueError(job)
    suffix = "" if update == 1000 else f".update{update}"
    path = folder / ("state.bin" + suffix)
    raw = path.read_bytes()
    actor, step = load_native(path)
    if step != 128 * update or int.from_bytes(raw[32:36], "little") != seed:
        raise ValueError(path)
    if name in ("mean", "concat", "others"):
        variant = {"mean": 3, "concat": 6, "others": 7}[name]
        if not isinstance(actor, SetsActor) or actor.weights.size != VARIANTS[variant - 1].count:
            raise ValueError(path)
    elif name == "pure":
        if not isinstance(actor, MinimalActor) or raw[:8] != b"LCPPO00P":
            raise ValueError(path)
    elif name == "card":
        if not isinstance(actor, CardActor):
            raise ValueError(path)
    elif type(actor) not in (list, tuple) or raw[:8] != b"LCPPO002":
        raise ValueError(path)
    return actor, hashlib.sha256(raw).hexdigest()


def evaluate(group):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    out = group / "arena"
    models = {(name, u): model(group, name, u) for name in NAMES for u in UPDATES}
    pairs = [(name, opp) for opp in ("v4", "v5") for name in NAMES] + list(combinations(NAMES, 2))
    for name, opp in pairs:
        for update in UPDATES:
            actor, sha = models[name, update]
            other, digest = models.get((opp, update), (None, None))
            file = out / f"{name}-{opp}-{update}.json"
            if file.exists():
                row = json.loads(file.read_text())
                if row["sha"] != sha or row["other_sha"] != digest:
                    raise ValueError(file)
                continue
            ok, totals, margin, moves, steps = jax.device_get(
                play(
                    actor, *bank, key, opp if other is None else "direct", record=True, other=other
                )
            )
            if not ok or margin.shape != (2 * DEALS,):
                raise ValueError(file)
            lengths = (moves[: int(steps)] >= 0).sum(0) / 3
            if not np.all((lengths >= 44) & (lengths <= 400)):
                raise ValueError(file)
            row = dict(
                seed=int(group.name[1:]),
                name=name,
                opponent=opp,
                updates=update,
                sha=sha,
                other_sha=digest,
                moves_per_round=lengths.mean(),
                **summarize(totals, margin),
            )
            np.savez(file.with_suffix(".npz"), totals=totals, margin=margin, lengths=lengths)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False, default=lambda x: x.item()))
            tmp.replace(file)
            print(name, opp, update, row["win"], row["margin"], flush=True)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
