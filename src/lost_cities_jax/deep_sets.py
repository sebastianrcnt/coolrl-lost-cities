"""Shared color encoders with mean pooling or ordered concatenation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Shape(NamedTuple):
    width: int
    hidden: int
    paired: bool
    concat: bool = False

    @property
    def context(self):
        return self.width * (5 if self.concat else 1)

    @property
    def outputs(self):
        return 51 if self.paired else 3

    @property
    def count(self):
        w, h = self.width, self.hidden
        extra = 3 * w * w + h * h if w == 256 else 0
        return 88 * w + (w + self.context + 32 + self.outputs) * h + extra


VARIANTS = (
    Shape(64, 64, False),
    Shape(256, 512, False),
    Shape(64, 64, True),
    Shape(256, 512, True),
    Shape(64, 64, False, True),
    Shape(64, 64, True, True),
)
SHAPES = {s.count: s for s in VARIANTS}
PARAMETERS = VARIANTS[0].count


class SetsActor(NamedTuple):
    weights: jax.Array


def combine(scores, colors, paired):
    """Placement + draw, optionally with general and same-color dot products."""
    joint = scores[:, :8, :2, None] + scores[:, None, None, 8:, 2]
    if paired:
        factors = scores[..., 3:].reshape(len(scores), 14, 3, 2, 8)
        q = factors[:, :8, :2]
        k = factors[:, 8:, 2]
        terms = jnp.einsum("biark,bdrk->biadr", q, k)
        same = colors[:, :, None, None] == (jnp.arange(6) - 1)
        joint += (terms[..., 0] + same * terms[..., 1]) * (8**-0.5)
    return joint


def logits(weights, obs, *, activation=jax.nn.relu):
    """Infer the architecture from the static length of the packed checkpoint."""
    shape = SHAPES[weights.size]
    w, h, context = shape.width, shape.hidden, shape.context
    batch = obs.shape[:-1]
    obs = obs.reshape(-1, 501)
    n = len(obs)
    cards = obs[:, :420].reshape(n, 5, 12, 7)
    ranks = jnp.maximum(0, jnp.arange(12) - 2)
    # Fold the three interchangeable investment cards into a single rank bin.
    counts = jnp.concatenate([cards[:, :, :3].sum(2, keepdims=True), cards[:, :, 3:]], axis=2)
    local = jnp.concatenate(
        [
            counts.reshape(n, 5, 70),
            obs[:, 423:453].reshape(n, 6, 5).transpose(0, 2, 1),
            obs[:, 471:].reshape(n, 2, 5, 3).transpose(0, 2, 1, 3).reshape(n, 5, 6),
            jnp.ones((n, 5, 1)),
            jnp.zeros((n, 5, 5)),
        ],
        axis=-1,
    )
    offset = 0

    def dense(x, out):
        nonlocal offset
        end = offset + x.shape[-1] * out
        kernel = weights[offset:end].reshape(x.shape[-1], out)
        offset = end
        return x @ kernel

    suits = activation(dense(local, w))
    if w == 256:
        suits = activation(dense(suits, w))
    pooled = suits.reshape(n, context) if shape.concat else suits.mean(axis=1)
    if w == 256:
        pooled = activation(dense(pooled, w))
        pooled = activation(dense(pooled, w))
    hand = jax.lax.top_k(cards[..., 0].reshape(n, 60), 8)[1]
    pile = cards[..., 3]
    pile_rank = jnp.where(pile.any(-1), ranks[pile.argmax(-1)], -1)
    rank = jnp.concatenate([ranks[hand % 12], -jnp.ones((n, 1), jnp.int32), pile_rank], 1)
    own = jnp.take_along_axis(suits, hand[..., None] // 12, axis=1)
    candidate = jnp.concatenate([own, jnp.zeros((n, 1, w)), suits], axis=1)
    global_info = jnp.concatenate(
        [pooled, obs[:, 420:423], obs[:, 453:471], jnp.ones((n, 1))], axis=1
    )
    shared = jnp.broadcast_to(global_info[:, None], (n, 14, context + 22))
    x = jnp.concatenate(
        [candidate, shared[..., :context], jax.nn.one_hot(rank, 10), shared[..., context:]], axis=-1
    )
    x = activation(dense(x, h))
    if w == 256:
        x = activation(dense(x, h))
    scores = dense(x, shape.outputs)
    assert offset == weights.size
    return combine(scores, hand // 12, shape.paired).reshape(*batch, 96)
