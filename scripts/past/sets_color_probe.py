"""Measure a policy's sensitivity to renaming colors on fixed legal states."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.deep_sets import VARIANTS, logits
from lost_cities_jax.native import load_native
from scripts.past.sets_comparison import write
from scripts.past.sets_draw_probe import reconstruct


def rotate(obs, shift):
    """Return renamed observations and an original-action to renamed-action map."""
    n = len(obs)
    perm = np.roll(np.arange(5), shift)
    inverse = np.argsort(perm)
    cards = obs[:, :420].reshape(n, 5, 12, 7)
    out = obs.copy()
    out[:, :420] = cards[:, perm].reshape(n, -1)
    out[:, 423:453] = obs[:, 423:453].reshape(n, 6, 5)[:, :, perm].reshape(n, -1)
    out[:, 471:] = obs[:, 471:].reshape(n, 2, 5, 3)[:, :, perm].reshape(n, -1)
    hand = np.nonzero(cards[..., 0].reshape(n, 60))[1].reshape(n, 8)
    new_ids = 12 * inverse[hand // 12] + hand % 12
    slots = np.argsort(np.argsort(new_ids, axis=1), axis=1)
    draws = np.r_[0, 1 + inverse]
    actions = slots[:, :, None] * 12 + np.r_[draws, 6 + draws]
    return out, actions.reshape(n, 96)


def sample(trace):
    with np.load(trace) as f:
        moves = f["moves"]
        obs, masks, scores, ok = jax.device_get(reconstruct(f["decks"], f["coins"], moves))
        if not ok:
            raise ValueError("Invalid trace")
        np.testing.assert_array_equal(
            np.diff(scores, axis=1)[:, 0] * (2 * f["seats"] - 1), f["margin"]
        )
        # One uniformly chosen live turn per match so long games do not dominate.
        turns = np.random.default_rng(0).integers((moves >= 0).sum(0))
        idx = turns, np.arange(moves.shape[1])
        return obs[idx], masks[idx]


def measure(weights, obs, masks):
    def policy(x, mapping):
        z = np.asarray(logits(weights, jnp.asarray(x)))
        aligned = np.take_along_axis(z, mapping, axis=1)
        return np.asarray(jax.nn.softmax(jnp.where(masks, aligned, -jnp.inf), axis=1))

    base = policy(obs, np.broadcast_to(np.arange(96), masks.shape))
    distances = []
    changes = []
    for shift in range(1, 5):
        q = policy(*rotate(obs, shift))
        distances.extend(abs(base - q).sum(1) / 2)
        # Do not count ties (including interchangeable investment cards) as changes.
        picked = base.argmax(1)
        changes.extend(q.max(1) - q[np.arange(len(obs)), picked] > 1e-5)
    return dict(
        states=len(obs),
        rotations=4,
        mean_tv=np.mean(distances),
        p95_tv=np.quantile(distances, 0.95),
        top1_changed=np.mean(changes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("files", nargs="+", type=Path, help="A C E F or C F G checkpoints")
    parser.add_argument("--remaining", action="store_true", help="Compare C F G")
    args = parser.parse_args()
    obs, masks = sample(args.trace)
    rows = []
    for name, path in zip("CFG" if args.remaining else "ACEF", args.files, strict=True):
        actor, step = load_native(path)
        if step != 64000 or actor.weights.size != VARIANTS["ABCDEFG".index(name)].count:
            raise ValueError(path)
        rows.append(dict(model=name, **measure(actor.weights, obs, masks)))
    write(args.output, rows)


if __name__ == "__main__":
    main()
