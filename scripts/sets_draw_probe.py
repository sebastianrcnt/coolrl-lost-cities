"""Do legal plays that cross a pile's rank change the pile vs stock preference?"""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.deep_sets import SHAPES, VARIANTS, logits
from lost_cities_jax.native import load_native


@jax.jit
def reconstruct(decks, coins, moves):
    env = jax.vmap(op.match_reset_from)(decks, coins)

    def step(state, action):
        mask = jax.vmap(op.match_legal_action_mask)(state)
        obs = jax.vmap(op.match_observation)(state, state.round.to_move)
        valid = (action < 0) == state.done
        action = jnp.maximum(action.astype(jnp.int32), 0)
        valid &= state.done | mask[jnp.arange(len(action)), action]
        after, _, _, _ = jax.vmap(op.match_step_with_round)(state, action)
        return after, (obs, mask, valid.all())

    final, (obs, masks, valid) = jax.lax.scan(step, env, moves)
    return obs, masks, jax.vmap(op.match_score)(final), valid.all() & final.done.all()


def cases(path):
    with np.load(path) as f:
        moves = f["moves"]
        x, masks, scores, ok = jax.device_get(reconstruct(f["decks"], f["coins"], moves))
        if not ok:
            raise ValueError("Invalid trace")
        np.testing.assert_array_equal(
            np.diff(scores, axis=1)[:, 0] * (2 * f["seats"] - 1), f["margin"]
        )
    obs, mask = x[moves >= 0], masks[moves >= 0].reshape(-1, 8, 2, 6)
    cards = obs[:, :420].reshape(-1, 60, 7)
    hand = np.nonzero(cards[..., 0])[1].reshape(-1, 8)
    ranks = np.maximum(np.arange(12) - 1, 0)
    pile = cards[:, :, 3].reshape(-1, 5, 12) @ ranks
    # One comparison per state and pile. Require legal numeric plays on
    # either side, choosing the nearest lower and higher held cards.
    value = ranks[hand % 12, None]
    valid = (hand[:, :, None] // 12 == np.arange(5)) & (value > 0)
    valid &= mask[:, :, 0, :1] & mask[:, :, 0, 1:]
    low = valid & (value < pile[:, None])
    high = valid & (value > pile[:, None])
    row, color = np.where(low.any(1) & high.any(1))
    if not len(row):
        raise ValueError("No bracketing plays")
    lo = 7 - low[:, ::-1].argmax(1)[row, color]
    hi = high.argmax(1)[row, color]
    return obs[row], lo, hi, color + 1


def measure(net, examples):
    obs, lo, hi, source = examples
    z = np.asarray(logits(net.weights, jnp.asarray(obs))).reshape(-1, 8, 2, 6)
    idx = np.arange(len(obs))

    def odds(slot):
        return z[idx, slot, 0, source] - z[idx, slot, 0, 0]

    a, b = odds(lo), odds(hi)

    def preference(t):
        return np.exp(-np.logaddexp(0, -t))

    return {
        "cases": len(obs),
        "lower": preference(a).mean(),
        "higher": preference(b).mean(),
        "reverse_to_stock": ((a > 1e-5) & (b < -1e-5)).mean(),
        "reverse_to_pile": ((a < -1e-5) & (b > 1e-5)).mean(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    examples = cases(args.trace)
    with args.output.open("w") as stream:
        writer = None
        for path in args.files:
            net, step = load_native(path)
            if step != 64000:
                raise ValueError(path)
            model = "ABCDEFG"[VARIANTS.index(SHAPES[net.weights.size])]
            row = {"model": model, **measure(net, examples)}
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
