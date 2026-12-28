"""Evaluate paired checkpoints for docs/plans/gae-investment.md."""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native

LAMBDAS = (50, 60, 70, 80, 90, 97)
SEEDS = range(1, 6)
UPDATES = range(250, 3001, 250)
GAMES = {"self": 1024, "v4": 1024, "v5": 128, "direct": 512}
METRICS = (
    "opens",
    "all_five",
    "negative_share",
    "early",
    "middle",
    "late",
    "first_draw",
    "win",
    "margin",
)
T95 = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445}


@jax.jit(static_argnames=("mode",))
def arena(net, other, initial, seats, key, mode):
    """Return counts by match and seat. Draw timing uses the pre-action deck."""
    n = len(seats)
    idx = jnp.arange(n)

    def step(carry):
        t, env, counts, invalid = carry
        live = ~env.done
        b = env.round
        who = b.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, who)
        logits = op.policy_logits(net, obs, mask, state=env, who=who)
        if mode == "direct":
            alt = op.policy_logits(other, obs, mask, state=env, who=who)
            logits = jnp.where((who == seats)[:, None], logits, alt)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        rival = live & (who != seats)
        if mode == "v4":
            move = jnp.where(rival, jax.vmap(op.expert_v4_action)(b), move)
        if mode == "v5":
            move = jnp.where(rival, op.search_actions(b, rival), move)
        invalid |= jnp.any(live & ~mask[idx, move])
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, move)
        end = (live & board.done)[:, None]
        prev = (b.col_len > 0).sum(-1)
        now = (board.col_len > 0).sum(-1)
        opened = (now > prev) & live[:, None]
        draws = b.draw_ptr[:, None].astype(jnp.int32) - 16
        points = jax.vmap(op.expedition_scores)(board)
        first = jnp.where(opened & (prev == 0), draws, 0) + 44 * (end & (now == 0))
        delta = jnp.stack(
            [
                end * now,
                end & (now == 5),
                end * (points < 0).sum(-1),
                opened & (draws < 12),
                opened & (draws >= 12) & (draws < 28),
                opened & (draws >= 28),
                first,
                end * points.sum(-1),
                end * jnp.ones_like(now),
            ],
            axis=-1,
        )
        return t + 1, after, counts + delta.astype(jnp.int32), invalid

    _, env, counts, invalid = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, jnp.zeros((n, 2, 9), jnp.int32), jnp.array(False)),
    )
    valid = env.done.all() & ~invalid & (counts[:, :, 7] == jax.vmap(op.match_score)(env)).all()
    return valid, counts[idx, seats], counts[idx, 1 - seats]


def metrics(a, b):
    if not (
        np.all(a[:, 8] == 3)
        and np.all(a[:, 3:6].sum(1) == a[:, 0])
        and np.all(a[:, 2] <= a[:, 0])
        and np.all((a[:, 6] >= 0) & (a[:, 6] <= 132))
    ):
        raise ValueError("Incomplete or inconsistent round totals")
    opens, five, red, early, middle, late, first, _, rounds = a.sum(0)
    margin = a[:, 7] - b[:, 7]
    return dict(
        zip(
            METRICS,
            (
                opens / rounds,
                five / rounds,
                red / opens if opens else None,
                early / rounds,
                middle / rounds,
                late / rounds,
                first / rounds,
                (margin > 0).mean(),
                margin.mean(),
            ),
            strict=True,
        )
    )


def interval(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    n = len(x)
    mean = float(x.mean()) if n else None
    if n < 2:
        return dict(n=n, mean=mean, low=None, high=None)
    half = T95[n] * x.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean=mean, low=mean - half, high=mean + half)


def decision(rows):
    def col(update, lam, metric="opens"):
        return np.array([rows[seed, update, lam, "v4"][metric] for seed in SEEDS])

    def tests(update):
        high = col(update, 97)
        full = (high >= 4.9) & (col(update, 97, "all_five") >= 0.90)
        checks = {"full": int(full.sum())}
        passed = checks["full"] >= 4
        for lam in (60, 70):
            x = col(update, lam)
            count = int(((3.5 <= x) & (x <= 4.7)).sum())
            gap = interval(high - x)
            checks[str(lam)] = dict(selective=count, gap=gap)
            passed = passed and count >= 4 and gap["low"] > 0
        return dict(checks, passed=bool(passed))

    low = int((col(250, 50) <= 0.5).sum())
    primary = tests(1000)
    early = col(1000, 97, "early") - (col(1000, 60, "early") + col(1000, 70, "early")) / 2
    return dict(
        proceed=low >= 4 and primary["passed"],
        low_count=low,
        ppo1000=primary,
        ppo3000=tests(3000),
        early_difference=interval(early),
    )


def report(root, rows):
    (root / "decision.json").unlink(missing_ok=True)
    expected = {
        (s, u, lam, bot)
        for s in SEEDS
        for u in UPDATES
        for lam in LAMBDAS
        for bot in ("self", "v4", "v5", *LAMBDAS)
        if bot != lam
    }
    if rows.keys() != expected:
        raise ValueError("Incomplete grid")

    def write(filename, records):
        tmp = root / (filename + ".tmp")
        with tmp.open("w") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(root / filename)

    raw = []
    grouped = {}
    for (seed, update, lam, bot), data in rows.items():
        raw.append(dict(seed=seed, update=update, lam=lam, opponent=bot, **data))
        for metric, value in data.items():
            grouped.setdefault((update, lam, bot, metric), []).append(value)
    write("seeds.csv", raw)
    write(
        "summary.csv",
        [
            dict(update=u, lam=lam, opponent=b, metric=m, **interval(v))
            for (u, lam, b, m), v in grouped.items()
        ],
    )
    result = decision(rows)
    tmp = root / "decision.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(root / "decision.json")
    print(result)


def evaluate(root):
    (root / "decision.json").unlink(missing_ok=True)
    jax.config.update("jax_default_matmul_precision", "highest")
    key = jax.random.PRNGKey(2026122702)
    banks = {n: op.paired_bank(2026122701, n // 2) for n in set(GAMES.values())}
    rows = {}
    for seed in SEEDS:
        folder = Path((root / f"verified-{seed}").read_text().strip())
        config = (folder / "config.log").read_text().splitlines()
        for i, lam in enumerate(LAMBDAS):
            fields = dict(x.split("=") for x in config[i].split())
            if (
                int(fields["model"]) != i
                or int(fields["seed"]) != seed
                or abs(float(fields["gae_lambda"]) - lam / 100) > 1e-6
            ):
                raise ValueError(config[i])
        for update in UPDATES:
            suffix = f".update{update}" if update < 3000 else ""
            nets = {}
            for i, lam in enumerate(LAMBDAS):
                path = folder / f"state.bin{suffix}.{i}"
                with path.open("rb") as stream:
                    header = stream.read(40)
                if header[:8] != b"LCPPO002" or int.from_bytes(header[32:36], "little") != seed:
                    raise ValueError(path)
                net, t = load_native(path)
                if t != 128 * update:
                    raise ValueError((folder, update, t))
                nets[lam] = net

            def play(lam, mode, rival=None):
                path = root / f"{seed}-{update}-{lam}-{rival or mode}.npz"
                size = GAMES[mode]
                if not path.exists():
                    valid, a, b = jax.device_get(
                        arena(nets[lam], nets.get(rival), *banks[size], key, mode)
                    )
                    if not valid:
                        raise ValueError(path)
                    temp = path.with_suffix(".tmp.npz")
                    np.savez(temp, a=a, b=b)
                    temp.replace(path)
                with np.load(path) as data:
                    a, b = data["a"], data["b"]
                if a.shape != b.shape or a.shape != (size, 9):
                    raise ValueError(path)
                if mode == "self":
                    a, b = np.vstack([a, b]), np.vstack([b, a])
                rows[seed, update, lam, rival or mode] = metrics(a, b)
                reverse = metrics(b, a)
                if rival:
                    rows[seed, update, rival, lam] = reverse

            for lam in LAMBDAS:
                for mode in ("self", "v4", "v5"):
                    play(lam, mode)
            for x, y in combinations(LAMBDAS, 2):
                play(x, "direct", y)
            print(f"seed={seed} update={update} rows={len(rows)}")
    report(root, rows)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
