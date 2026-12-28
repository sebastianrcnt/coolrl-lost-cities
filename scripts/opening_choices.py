"""How often does a policy pass up its fifth color and what does that color earn?"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from opening_arena import ROOT, checkpoint, load

from lost_cities_jax import opponents as op
from lost_cities_jax.types import CARDS_PER_COLOR, MAX_STEPS, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


@jax.jit
def choices(net, initial, key):
    # One first round per independent deal. Track both seats separately.
    idx = jnp.arange(len(initial.done))
    seats = jnp.arange(2)

    def step(carry):
        t, s, done, counts, results = carry
        who = s.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(s)
        logits = op.policy_logits(net, jax.vmap(op.match_observation)(s, who), mask)
        action = jax.random.categorical(jax.random.fold_in(key, t), logits)
        hand = jax.vmap(op.current_hand_sorted)(s.round)
        col, slot = divmod(hand, CARDS_PER_COLOR)
        opened = s.round.col_len[idx, who] > 0
        new = ~jnp.take_along_axis(opened, col, axis=1)
        possible = ~done & (opened.sum(1) == 4) & new.any(1)
        plays = action // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY
        selected = action // (N_DRAW_SOURCES * N_PLACE_TYPES)
        starts = possible & plays & new[idx, selected]
        total = jnp.where(new & (slot >= 3), slot - 1, 0).sum(1)
        first = possible & (counts[idx, who, 0] == 0)
        updates = jnp.stack(
            [
                possible,
                first & starts,
                starts,
                starts * total,
                starts * col[idx, selected],
                starts & (total < 10),
                starts & (total >= 20),
                starts & (60 - s.round.draw_ptr <= 10),
                possible & (total < 10),
                possible & (total >= 20),
            ],
            axis=-1,
        ).astype(jnp.int32)
        counts = counts.at[idx, who].add(updates)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, action)
        ended = board.done & ~done
        pts = jax.vmap(op.expedition_scores)(board)[idx[:, None], seats, counts[:, :, 4]]
        k = (board.col_len > 0).sum(-1)
        results = jnp.where(ended[:, None, None], jnp.stack([pts, k], -1), results)
        return t + 1, after, done | ended, counts, results

    z = (
        0,
        initial,
        jnp.zeros(len(idx), bool),
        jnp.zeros((len(idx), 2, 10), jnp.int32),
        jnp.zeros((len(idx), 2, 2), jnp.int32),
    )
    _, _, done, counts, results = jax.lax.while_loop(
        lambda c: (c[0] < MAX_STEPS) & ~c[2].all(), step, z
    )
    return counts, results, done.all()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seed", type=int, default=20270305)
    p.add_argument("--deals", type=int, default=8192)
    p.add_argument("--steps", type=int, nargs="+", default=[3000])
    args = p.parse_args()
    env, _ = op.paired_bank(args.seed, args.deals)
    env = jax.tree.map(lambda x: x[: args.deals], env)
    key = jax.random.PRNGKey(args.seed + 1)
    root = ROOT / "choices"
    root.mkdir(parents=True, exist_ok=True)
    for name in args.arms:
        for step in args.steps:
            net, cap = load(checkpoint(name, step))
            if cap != 5:
                raise ValueError("Only unrestricted policies are covered")
            counts, results, done = jax.device_get(choices(net, env, key))
            n, immediate, took, total, _, low, high, late, weak, strong = counts.reshape(-1, 10).T
            pts, k = results.reshape(-1, 2).T
            assert done and np.array_equal(k == 5, took)
            opened = took.astype(bool)

            def rate(numerator, denominator):
                return float(numerator.sum() / denominator.sum()) if denominator.sum() else None

            row = dict(
                arm=name,
                step=step,
                seed=args.seed,
                deals=args.deals,
                rounds=len(k),
                opportunity=int((n > 0).sum()),
                immediate=rate(immediate, n > 0),
                opened=int(took.sum()),
                eventually=rate(took, n > 0),
                after_pass=rate(took - immediate, (n > 0) - immediate),
                total=rate(total, took),
                under10=rate(low, took),
                at_least20=rate(high, took),
                late=rate(late, took),
                take_weak=rate(low, weak),
                take_strong=rate(high, strong),
                points=rate(pts * opened, took),
                loss=rate((pts < 0) & opened, took),
            )
            dest = root / f"{name}_{step:04d}_{args.seed}.json"
            dest.write_text(json.dumps(row, indent=2))
            np.savez_compressed(dest.with_suffix(".npz"), counts=counts, results=results)
            print(row, flush=True)


if __name__ == "__main__":
    main()
