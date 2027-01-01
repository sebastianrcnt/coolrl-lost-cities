"""Sequential Halving on the LCSS v2.1 questions, with the four options as candidates.

Plan, fixed before scoring: docs/plans/halving-lcss.md. ``score`` writes the picks and
``report`` compares them with the recorded picks of the learned models.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts import lcss as L
from scripts.lcss3 import BANKS

RECORD = Path("docs/results/scratchpad/2027-01-01-lcss-v21/test.json")
WITHDRAWN = "open_small"
LAST_CARD = ("bonus", "wager", "late_open")
LEARNED = dict(
    noattn1k="어텐션 없는 색 토큰, 1,000회",
    attn1k="트랜스포머, 1,000회",
    others="Deep Sets G, 1,000회",
    mean="Deep Sets C, 1,000회",
    card="Card Head, 1,000회",
    standard="표준 MLP, 1,000회",
    pure="Pure MLP, 1,000회",
    noattn3k="어텐션 없는 색 토큰, 3,000회",
    attn3k="트랜스포머, 3,000회",
)
MAIN = ("strict-10000", "noattn1k")


def load(split):
    bank = json.loads((BANKS / f"{split}.json").read_text())
    if L.digest(bank["items"]) != bank["sha256"]:
        raise ValueError("The bank does not match its hash")
    return bank


def score(split, kernel, budgets, seeds, output):
    import jax
    import jax.numpy as jnp

    from lost_cities_jax.halving import choose
    from lost_cities_jax.halving_native import Kernel

    bank = load(split)
    items = bank["items"]
    positions = [L.rebuild(i) for i in items]
    states = jax.tree.map(jnp.asarray, L.stack(positions))
    menus = np.zeros((len(items), 4, 96), bool)
    for i, (item, pos) in enumerate(zip(items, positions)):
        for k, option in enumerate(item["options"]):
            menus[i, k, L.equivalents(pos, option)] = True
    answer = np.array([i["answer"] for i in items])
    kernel, out = Kernel(kernel), {}
    for rule in ("strict", "expert"):
        for budget in budgets:
            for seed in range(seeds):
                start = time.time()
                moves, _ = choose(
                    states,
                    np.ones(len(items), bool),
                    jax.random.fold_in(jax.random.PRNGKey(2027010202), seed),
                    rule,
                    budget,
                    kernel=kernel,
                    allowed=menus.any(1),
                )
                chosen = menus[np.arange(len(items)), :, moves]
                if not (chosen.sum(1) == 1).all():
                    raise ValueError("A move outside the four options")
                picks = chosen.argmax(1)
                out[f"{rule}-{budget}-{seed}"] = picks.tolist()
                took = time.time() - start
                print(rule, budget, seed, (picks == answer).sum(), f"{took:.1f}s", flush=True)
    output.write_text(json.dumps(dict(sha256=bank["sha256"], picks=out)) + "\n")


def pair_hits(items, picks):
    """Seed by pair, with the type and grade of every pair."""
    sets = {}
    for i, item in enumerate(items):
        if item["type"] != WITHDRAWN:
            sets.setdefault(item["set"], []).append(i)
    rows = np.array(list(sets.values()))
    answer = np.array([i["answer"] for i in items])
    right = (np.atleast_2d(picks) == answer)[:, rows].all(2)
    kind = np.array([items[i]["type"] for i in rows[:, 0]])
    return right, kind, np.array([items[i]["grade"] for i in rows[:, 0]])


def difference(a, b, kind, draws=10000, seed=0):
    """Mean of a minus mean of b. Resamples pairs within types, and the seeds of each side."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(kind == k) for k in np.unique(kind)]
    got = np.empty(draws)
    for i in range(draws):
        col = np.concatenate([rng.choice(g, len(g)) for g in groups])
        one = a[rng.integers(len(a), size=len(a))].mean(0)[col].mean()
        got[i] = one - b[rng.integers(len(b), size=len(b))].mean(0)[col].mean()
    return 100 * (a.mean() - b.mean()), *(100 * np.quantile(got, (0.025, 0.975)))


def report(path, output):
    bank, search = load("test"), json.loads(path.read_text())
    record = json.loads(RECORD.read_text())
    if not bank["sha256"] == search["sha256"] == record["sha256"]:
        raise ValueError("The picks belong to another bank")
    picks = {**record["picks"], **search["picks"]}
    groups = {}
    for name in picks:
        groups.setdefault(name.rpartition("-")[0] or name, []).append(picks[name])
    hits = {}
    for name, rows in groups.items():
        hits[name], kind, grade = pair_hits(bank["items"], np.array(rows))
    parts = {
        "전체": kind != "",
        "계산·논증": grade == "P",
        "덱 1장": np.isin(kind, LAST_CARD),
        "덱 2~3장": (grade == "P") & ~np.isin(kind, LAST_CARD),
        "원칙": grade == "R",
        **{k: kind == k for k in dict.fromkeys(kind[np.argsort(grade, kind="stable")])},
    }
    lines = ["| 플레이어 | " + " | ".join(f"{k} ({v.sum()})" for k, v in parts.items()) + " |"]
    lines += ["|---" + "|---:" * len(parts) + "|"]
    order = [n for n in hits if n.startswith(("strict", "expert"))] + ["v5", "v4", *LEARNED]
    for name in order:
        cells = [f"{100 * hits[name][:, v].mean():.1f}" for v in parts.values()]
        lines.append(f"| {LEARNED.get(name, name)} | " + " | ".join(cells) + " |")
    lines += ["", "| 비교 | 계산·논증 | 덱 2~3장 | 원칙 |", "|---|---:|---:|---:|"]
    for a in ("strict-10000", "expert-10000"):
        for b in LEARNED:
            cells = []
            for part in ("계산·논증", "덱 2~3장", "원칙"):
                v = parts[part]
                mean, low, high = difference(hits[a][:, v], hits[b][:, v], kind[v])
                cells.append(f"{mean:+.1f} [{low:+.1f}, {high:+.1f}]")
            mark = " (주 비교)" if (a, b) == MAIN else ""
            lines.append(f"| {a} − {LEARNED[b]}{mark} | " + " | ".join(cells) + " |")
    output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("--split", default="test", choices=("human", "test"))
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[10**k for k in (3, 4, 5, 6)])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--picks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        score(args.split, args.kernel, args.budgets, args.seeds, args.output)
    else:
        report(args.picks, args.output)


if __name__ == "__main__":
    main()
