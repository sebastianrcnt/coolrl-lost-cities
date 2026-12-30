"""Shared color encoders with invariant pooling or ordered concatenation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Shape(NamedTuple):
    width: int
    hidden: int
    paired: bool
    concat: bool = False
    others: bool = False
    auxiliary: bool = False
    length_input: bool = False

    @property
    def context(self):
        return self.width * (5 if self.concat else 2 if self.others else 1)

    @property
    def outputs(self):
        return 51 if self.paired else 3

    @property
    def count(self):
        w, h = self.width, self.hidden
        extra = 3 * w * w + h * h if w == 256 else 18 * w * self.auxiliary
        return 88 * w + (w + self.context + 32 + 16 * self.length_input + self.outputs) * h + extra


VARIANTS = (
    Shape(64, 64, False),
    Shape(256, 512, False),
    Shape(64, 64, True),
    Shape(256, 512, True),
    Shape(64, 64, False, True),
    Shape(64, 64, True, True),
    Shape(64, 64, True, others=True),
    Shape(64, 64, True, concat=True, auxiliary=True),
    Shape(64, 64, True, concat=True, length_input=True),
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


def remaining_context(suits, hand_colors):
    """Mean and coordinatewise max excluding the target, including all for stock."""
    # Six contexts suffice for all fourteen candidates. Index 0 is stock.
    include = jnp.arange(5)[None, :] != (jnp.arange(6)[:, None] - 1)
    keep = include[None, :, :, None]
    x = suits[:, None]
    avg = jnp.where(keep, x, 0).sum(2) / include.sum(1)[None, :, None]
    peak = jnp.where(keep, x, -jnp.inf).max(2)
    sources = jnp.concatenate([avg, peak], axis=-1)
    held = jnp.take_along_axis(sources, hand_colors[..., None] + 1, axis=1)
    return jnp.concatenate([held, sources], axis=1)


def length_features(cards, hand):
    """Own expedition lengths before playing. The stock has no color."""
    lengths = cards[..., 1].sum(-1).astype(jnp.int32)
    held = jnp.take_along_axis(lengths, hand // 12, axis=1)
    stock = -jnp.ones((len(cards), 1), jnp.int32)
    return jax.nn.one_hot(jnp.concatenate([held, stock, lengths], axis=1), 16, dtype=cards.dtype)


def logits(weights, obs, *, activation=jax.nn.relu, with_aux=False):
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
    if shape.others:
        shared = remaining_context(suits, hand // 12)
    else:
        shared = jnp.broadcast_to(pooled[:, None], (n, 14, context))
    info = jnp.concatenate([obs[:, 420:423], obs[:, 453:471], jnp.ones((n, 1))], axis=1)
    extra = jnp.broadcast_to(info[:, None], (n, 14, 22))
    x = jnp.concatenate([candidate, shared, jax.nn.one_hot(rank, 10), extra], axis=-1)
    if shape.length_input:
        x = jnp.concatenate([x, length_features(cards, hand)], axis=-1)
    x = activation(dense(x, h))
    if w == 256:
        x = activation(dense(x, h))
    scores = dense(x, shape.outputs)
    assert offset + 18 * w * shape.auxiliary == weights.size
    policy = combine(scores, hand // 12, shape.paired).reshape(*batch, 96)
    if with_aux:
        if not shape.auxiliary:
            raise ValueError("This model has no auxiliary heads")
        return policy, dense(suits, 18).reshape(*batch, 5, 18)
    return policy


def auxiliary_targets(obs):
    own = obs[..., :420].reshape(*obs.shape[:-1], 5, 12, 7)[..., 1]
    length = own.sum(-1)
    bets = own[..., :3].sum(-1)
    pips = own[..., 3:] @ jnp.arange(2, 11, dtype=own.dtype)
    score = jnp.where(length > 0, (pips - 20) * (1 + bets) + 20 * (length >= 8), 0)
    return length, bets, score


def auxiliary_loss(pred, obs, bonus_weight=1):
    length, bets, score = auxiliary_targets(obs)
    weight = jnp.where(length >= 8, float(bonus_weight), 1.0)

    def ce(z, target):
        return -(jax.nn.log_softmax(z) * jax.nn.one_hot(target.astype(jnp.int32), z.shape[-1])).sum(
            -1
        )

    return (
        0.1
        * (
            weight
            * (
                ce(pred[..., :13], length)
                + ce(pred[..., 13:17], bets)
                + 0.5 * (pred[..., 17] - score / 40) ** 2
            )
        ).mean()
    )
