"""Reference for the native color-equivariant, two-level set policy."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

PARAMETERS = (88 + 160 + 3) * 64


class SetsActor(NamedTuple):
    weights: jax.Array


def logits(weights, obs):
    """Score placements and sources independently, then add before masking."""
    batch = obs.shape[:-1]
    obs = obs.reshape(-1, 501)
    n = len(obs)
    cards = obs[:, :420].reshape(n, 5, 12, 7)
    # Sum the embeddings of the twelve cards in each color. Rank zero
    # represents any investment card regardless of its physical ID.
    ranks = jnp.maximum(0, jnp.arange(12) - 2)
    table = weights[: 70 * 64].reshape(10, 7, 64)
    colored = jnp.einsum("bcrl,rlh->bch", cards, table[ranks])
    local = jnp.concatenate(
        [
            obs[:, 423:453].reshape(n, 6, 5).transpose(0, 2, 1),
            obs[:, 471:].reshape(n, 2, 5, 3).transpose(0, 2, 1, 3).reshape(n, 5, 6),
            jnp.ones((n, 5, 1)),
        ],
        axis=-1,
    )
    suits = jax.nn.relu(colored + local @ weights[70 * 64 : 83 * 64].reshape(13, 64))
    hand = jax.lax.top_k(cards[..., 0].reshape(n, 60), 8)[1]
    pile = cards[..., 3]
    pile_rank = jnp.where(pile.any(-1), ranks[pile.argmax(-1)], -1)
    rank = jnp.concatenate([ranks[hand % 12], -jnp.ones((n, 1), jnp.int32), pile_rank], 1)
    own = jnp.take_along_axis(suits, hand[..., None] // 12, axis=1)
    candidate = jnp.concatenate([own, jnp.zeros((n, 1, 64)), suits], axis=1)
    global_info = jnp.concatenate(
        [suits.mean(axis=1), obs[:, 420:423], obs[:, 453:471], jnp.ones((n, 1))], axis=1
    )
    shared = jnp.broadcast_to(global_info[:, None], (n, 14, 86))
    x = jnp.concatenate(
        [candidate, shared[..., :64], jax.nn.one_hot(rank, 10), shared[..., 64:]], axis=-1
    )
    h = jax.nn.relu(x @ weights[88 * 64 : -192].reshape(160, 64))
    scores = h @ weights[-192:].reshape(64, 3)
    joint = scores[:, :8, :2, None] + scores[:, None, None, 8:, 2]
    return joint.reshape(*batch, 96)
