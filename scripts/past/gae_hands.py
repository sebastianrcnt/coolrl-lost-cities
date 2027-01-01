"""PPO3000 policy mass on unopened colors in fixed V4 versus V4 states."""

import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native

STRENGTH = 53  # up to 3 + ... + 10 = 52
BINS = (0, 2, 6, 10, 14, 18, 22, 26, STRENGTH)
MODELS = ((50, 0), (60, 1), (97, 5))


def features(hand, mask, unopened):
    """One eligibility flag, numeric sum and investment count per color."""
    color, slot = divmod(hand, 12)
    member = color[:, :, None] == jnp.arange(5)
    playable = mask.reshape(-1, 8, 2, 6)[:, :, 0, :].any(-1)
    keep = unopened & (member & playable[:, :, None]).any(1)
    total = (member * jnp.where(slot < 3, 0, slot - 1)[:, :, None]).sum(1)
    invest = (member & (slot < 3)[:, :, None]).sum(1)
    return keep, total, invest


def opening_mass(hand, prob):
    place = prob.reshape(-1, 8, 2, 6)[:, :, 0, :].sum(-1)
    return (place[:, :, None] * (hand[:, :, None] // 12 == jnp.arange(5))).sum(1)


@jax.jit
def step(env):
    b = env.round
    who = b.to_move.astype(jnp.int32)
    idx = jnp.arange(len(who))
    mask = jax.vmap(op.match_legal_action_mask)(env)
    hand = jax.vmap(op.current_hand_sorted)(b)
    unopened = b.col_len[idx, who] == 0
    keep, total, invest = features(hand, mask, unopened)
    obs = jax.vmap(op.match_observation)(env, who)
    move = jax.vmap(op.expert_v4_action)(b)
    valid = (env.done | mask[idx, move]).all()
    after, _, _, board = jax.vmap(op.match_step_with_round)(env, move)
    return after, valid, board.done & ~env.done, (obs, mask, hand, keep, total, invest)


@jax.jit
def predict(net, obs, mask, hand):
    logits = op.policy_logits(net, obs, mask)
    return opening_mass(hand, jax.nn.softmax(logits))


def positions():
    env = jax.vmap(op.match_reset_from)(*op.match_bank(2026122902, 2048))
    rounds = np.zeros(2048, dtype=int)
    states = []
    turns = 0
    for _ in range(op.MATCH_SCAN_STEPS):
        live = ~np.asarray(env.done)
        if not live.any():
            break
        turns += live.sum()
        env, valid, end, arrays = step(env)
        if not valid:
            raise ValueError("Illegal V4 move")
        rounds += np.asarray(end)
        data = jax.device_get(arrays)
        eligible = data[3].any(1)
        if (eligible & ~live).any():
            raise ValueError("Post-terminal state")
        states.append(tuple(a[eligible] for a in data))
    if not np.all(rounds == 3) or not env.done.all():
        raise ValueError("Incomplete matches")
    obs, mask, hand, keep, total, invest = map(np.concatenate, zip(*states, strict=True))
    print(f"turns={turns} eligible={len(obs)} color_pairs={keep.sum()}")
    return obs, mask, hand, keep, total, invest


def averages(count, sums, start, end):
    n = count[start:end].sum()
    return (int(n), float(sums[start:end].sum() / n) if n else None)


def main(root, old):
    jax.config.update("jax_default_matmul_precision", "highest")
    obs, mask, hand, keep, total, invest = positions()
    index = invest[keep] * STRENGTH + total[keep]
    count = np.bincount(index, minlength=4 * STRENGTH).reshape(4, -1)
    exact, curve, contrast = [], [], []
    for seed in range(1, 6):
        folder = Path((old / f"verified-{seed}").read_text().strip())
        for lam, model in MODELS:
            net, t = load_native(folder / f"state.bin.{model}")
            if t != 3000 * 128:
                raise ValueError(t)
            mass = np.concatenate(
                [
                    np.asarray(
                        predict(net, obs[i : i + 2048], mask[i : i + 2048], hand[i : i + 2048])
                    )
                    for i in range(0, len(obs), 2048)
                ]
            )
            if not np.isfinite(mass).all() or mass.min() < 0 or mass.sum(1).max() > 1.00001:
                raise ValueError("Invalid policy probabilities")
            sums = np.bincount(index, weights=mass[keep], minlength=4 * STRENGTH).reshape(4, -1)
            for w, (c, s) in enumerate(zip(count, sums, strict=True)):
                for k in np.flatnonzero(c):
                    exact.append((seed, lam, w, k, c[k], s[k] / c[k]))
                for lo, hi in zip(BINS, BINS[1:]):
                    n, p = averages(c, s, lo, hi)
                    if n:
                        curve.append((seed, lam, w, lo, hi - 1, n, p))
                n1, p1 = averages(c, s, 2, 10)
                n2, p2 = averages(c, s, 14, STRENGTH)
                delta = p2 - p1 if min(n1, n2) >= 100 else None
                contrast.append((seed, lam, w, n1, p1, n2, p2, delta))
            print(f"seed={seed} lambda={lam}")
    for name, header, rows in (
        ("exact", "sum,n,probability", exact),
        ("curve", "lo,hi,n,probability", curve),
        ("contrast", "weak_n,weak_p,strong_n,strong_p,strong_minus_weak", contrast),
    ):
        with (root / f"{name}.csv").open("w") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("seed,lam,wagers," + header).split(","))
            writer.writerows(rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
