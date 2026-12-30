"""Optional shared scoring function for each sorted hand slot, using public actor inputs."""

from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from lost_cities_jax.types import (
    CARD_CHANNELS,
    CARD_OBS_DIM,
    CARDS_PER_COLOR,
    HAND_SIZE,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
)


class CardIdActor(NamedTuple):
    """Dense MLP with one set of placement/draw logits per absolute card ID."""

    base: tuple


def slot_logits(obs, logits):
    cards = obs[..., :CARD_OBS_DIM].reshape(*obs.shape[:-1], N_CARDS, CARD_CHANNELS)
    ids = jax.lax.top_k(cards[..., 0], HAND_SIZE)[1]
    by_id = logits.reshape(*logits.shape[:-1], N_CARDS, N_PLACE_TYPES * N_DRAW_SOURCES)
    return jnp.take_along_axis(by_id, ids[..., None], axis=-2).reshape(
        *logits.shape[:-1], N_ACTIONS
    )


class CardInputActor(NamedTuple):
    """Standard dense actor with the eight card feature vectors appended."""

    base: tuple


class CardActor(NamedTuple):
    base: tuple
    head: dict


class SplitCardActor(NamedTuple):
    """The head selects placement and the base selects a conditional draw."""

    base: tuple
    head: dict


def conditional_draw_logits(logits, mask):
    """Normalize each placement separately, including empty groups in finished games."""
    shape = (*logits.shape[:-1], -1, N_DRAW_SOURCES)
    legal = mask.reshape(shape)
    draws = jnp.where(legal, logits.reshape(shape), -jnp.inf)
    # Avoid an all -inf log-softmax for an illegal placement.
    draws = jnp.where(legal.any(axis=-1, keepdims=True), draws, 0.0)
    logp = jax.nn.log_softmax(draws, axis=-1)
    return jnp.where(legal, logp, 0.0).reshape(logits.shape)


def card_features(obs, minimal=False, *, suits=False):
    """Align public features with eight hand slots or five colors."""
    shape = obs.shape[:-1]
    x = obs.reshape(-1, obs.shape[-1])
    cards = x[:, :CARD_OBS_DIM].reshape(-1, N_CARDS, CARD_CHANNELS)
    hand = cards[:, :, 0]
    # Within equal values top_k returns the lower index first.
    ids = jax.lax.top_k(hand, HAND_SIZE)[1]
    colors, slots = divmod(ids, CARDS_PER_COLOR)
    board = cards[:, :, 1].reshape(-1, N_COLORS, CARDS_PER_COLOR)
    row = jnp.arange(len(x))[:, None]
    if suits:
        colors = jnp.broadcast_to(jnp.arange(N_COLORS), (len(x), N_COLORS))
    opened = (board.sum(-1) > 0)[row, colors]
    if minimal:
        return opened.astype(x.dtype).reshape(*shape, colors.shape[1], 1)
    ranks = jnp.maximum(jnp.arange(CARDS_PER_COLOR) - 1, 0).at[:3].set(0).astype(x.dtype)
    ranks_in_hand = ranks[slots]
    by_color = hand.reshape(-1, N_COLORS, CARDS_PER_COLOR)
    own_top = x[:, CARD_OBS_DIM + 3 : CARD_OBS_DIM + 3 + N_COLORS] * 10
    rival_top = x[:, CARD_OBS_DIM + 3 + N_COLORS : CARD_OBS_DIM + 3 + 2 * N_COLORS] * 10
    own_top = jnp.rint(own_top)
    playable = by_color * (ranks > own_top[:, :, None])
    sums = (playable * ranks).sum(-1)
    lowest = jnp.min(jnp.where(playable > 0, ranks, 11), axis=-1)
    opp = cards[:, :, 2].reshape(-1, N_COLORS, CARDS_PER_COLOR)
    left = x[:, CARD_OBS_DIM, None]
    if suits:
        piles = cards[:, :, 3].reshape(-1, N_COLORS, CARDS_PER_COLOR)
        ranks_in_hand = (piles * ranks).sum(-1)
        investment = piles[:, :, :3].sum(-1)
        detail = opp.sum(-1) / 8
    else:
        investment = slots < 3
        detail = ranks_in_hand == lowest[row, colors]
    features = jnp.stack(
        [
            opened,
            ranks_in_hand / 10,
            investment,
            own_top[row, colors] / 10,
            board[:, :, :3].sum(-1)[row, colors] / 3,
            board.sum(-1)[row, colors] / 8,
            (board * ranks).sum(-1)[row, colors] / 30,
            sums[row, colors] / 20,
            playable.sum(-1)[row, colors] / 4,
            detail,
            by_color[:, :, :3].sum(-1)[row, colors] / 3,
            rival_top[row, colors] / 10,
            opp[:, :, :3].sum(-1)[row, colors] / 3,
            (opp.sum(-1) > 0)[row, colors],
            jnp.broadcast_to(left, colors.shape),
            jnp.broadcast_to((board.sum(-1) > 0).mean(-1, keepdims=True), colors.shape),
        ],
        axis=-1,
    )
    return features.reshape(*shape, colors.shape[1], -1)


RAW_CARD_DIM = 4 * CARDS_PER_COLOR + 1
RAW_CARD_WEIGHTS = (RAW_CARD_DIM + 1) * 32 + 33 * N_PLACE_TYPES


def raw_card_features(obs):
    """One-hot candidate and same-color location masks, in sorted hand order."""
    x = obs.reshape(-1, obs.shape[-1])
    cards = x[:, :CARD_OBS_DIM].reshape(-1, N_CARDS, CARD_CHANNELS)
    ids = jax.lax.top_k(cards[:, :, 0], HAND_SIZE)[1]
    colors, slots = divmod(ids, CARDS_PER_COLOR)
    masks = cards[:, :, :3].reshape(-1, N_COLORS, CARDS_PER_COLOR, 3)
    local = masks[jnp.arange(len(x))[:, None], colors].swapaxes(-1, -2)
    candidate = jax.nn.one_hot(slots, CARDS_PER_COLOR, dtype=x.dtype)
    deck = jnp.broadcast_to(x[:, CARD_OBS_DIM, None, None], (*ids.shape, 1))
    raw = jnp.concatenate((candidate, local.reshape(*ids.shape, -1), deck), axis=-1)
    return raw.reshape(*obs.shape[:-1], HAND_SIZE, RAW_CARD_DIM)


class CardHead(nn.Module):
    minimal: bool = False
    raw: bool = False

    @nn.compact
    def __call__(self, obs):
        features = raw_card_features(obs) if self.raw else card_features(obs, self.minimal)
        h = nn.relu(nn.Dense(32, name="shared")(features))
        # Zero residual at update 0 keeps the original random policy exactly.
        delta = nn.Dense(N_PLACE_TYPES, kernel_init=nn.initializers.zeros, name="placement")(h)
        return jnp.broadcast_to(delta[..., None], (*delta.shape, N_DRAW_SOURCES)).reshape(
            *obs.shape[:-1], N_ACTIONS
        )


def suit_delta(params, obs):
    """Color-shared placement and optional post-placement draw corrections."""
    x = card_features(obs, suits=True)
    cards = obs[..., :CARD_OBS_DIM].reshape(*obs.shape[:-1], N_CARDS, CARD_CHANNELS)
    colors = jax.lax.top_k(cards[..., 0], HAND_SIZE)[1] // CARDS_PER_COLOR

    def project(w):
        hidden = nn.relu(x @ w[:512].reshape(16, 32) + w[512:544])
        return hidden @ w[544:608].reshape(32, 2) + w[608:]

    placement = jnp.take_along_axis(project(params["expedition"]), colors[..., None], axis=-2)
    delta = jnp.repeat(placement[..., None], N_DRAW_SOURCES, axis=-1)
    if "draw" in params:
        same = colors[..., None] == jnp.arange(N_COLORS)
        playing = same[..., None, :] & (jnp.arange(2)[:, None] == 0)
        rank = card_features(obs)[..., 1, None, None]
        top = jnp.where(playing, rank, x[..., None, None, :, 3])
        usable = jnp.where(
            x[..., None, None, :, 2] > 0, top == 0, x[..., None, None, :, 1] > top
        )
        draw = project(params["draw"])
        bonus = jnp.where(usable, draw[..., None, None, :, 0], draw[..., None, None, :, 1])
        delta = delta.at[..., 1:].add(bonus)
    return delta.reshape(*obs.shape[:-1], N_ACTIONS)


def card_delta(params, obs):
    if "expedition" in params:
        base = {k: params[k] for k in ("shared", "placement")}
        return card_delta(base, obs) + suit_delta(params, obs)
    if "slots" in params:
        # One independent [16 -> 32 -> 2] MLP per sorted hand slot.
        w = params["slots"]
        x = card_features(obs)
        h = jnp.einsum("...si,sih->...sh", x, w[:, :512].reshape(HAND_SIZE, 16, 32))
        h = jax.nn.relu(h + w[:, 512:544])
        delta = jnp.einsum("...sh,shp->...sp", h, w[:, 544:608].reshape(HAND_SIZE, 32, 2))
        delta = delta + w[:, 608:610]
        return jnp.repeat(delta, N_DRAW_SOURCES, axis=-1).reshape(*obs.shape[:-1], N_ACTIONS)
    if "qkv" in params:
        return attention_delta(params, obs)
    width = params["shared"]["kernel"].shape[0]
    return CardHead(minimal=width == 1, raw=width == RAW_CARD_DIM).apply({"params": params}, obs)


def attention_delta(params, obs):
    """FP32 reference and evaluation path for the CUDA two-head residual."""
    shared, placement = params["shared"], params["placement"]
    h = nn.relu(card_features(obs) @ shared["kernel"] + shared["bias"])
    packed = (h @ params["qkv"]).reshape(*h.shape[:-1], 3, 2, 16)
    q, k, v = jnp.moveaxis(packed, -3, 0)
    scores = jnp.einsum("...ihd,...jhd->...hij", q, k) * 0.25
    mixed = jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(scores, axis=-1), v)
    h = h + mixed.reshape(h.shape) @ params["projection"]
    delta = h @ placement["kernel"] + placement["bias"]
    return jnp.repeat(delta.reshape(*obs.shape[:-1], -1), N_DRAW_SOURCES, axis=-1)
