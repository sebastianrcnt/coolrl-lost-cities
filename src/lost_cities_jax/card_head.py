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


class CardActor(NamedTuple):
    base: tuple
    head: dict


def card_features(obs, minimal=False):
    """Align already visible card and color information with the eight action slots."""
    shape = obs.shape[:-1]
    x = obs.reshape(-1, obs.shape[-1])
    cards = x[:, :CARD_OBS_DIM].reshape(-1, N_CARDS, CARD_CHANNELS)
    hand = cards[:, :, 0]
    # Within equal values top_k returns the lower index first.
    ids = jax.lax.top_k(hand, HAND_SIZE)[1]
    colors, slots = divmod(ids, CARDS_PER_COLOR)
    board = cards[:, :, 1].reshape(-1, N_COLORS, CARDS_PER_COLOR)
    row = jnp.arange(len(x))[:, None]
    opened = (board.sum(-1) > 0)[row, colors]
    if minimal:
        return opened.astype(x.dtype).reshape(*shape, HAND_SIZE, 1)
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
    features = jnp.stack(
        [
            opened,
            ranks_in_hand / 10,
            slots < 3,
            own_top[row, colors] / 10,
            board[:, :, :3].sum(-1)[row, colors] / 3,
            board.sum(-1)[row, colors] / 8,
            (board * ranks).sum(-1)[row, colors] / 30,
            sums[row, colors] / 20,
            playable.sum(-1)[row, colors] / 4,
            ranks_in_hand == lowest[row, colors],
            by_color[:, :, :3].sum(-1)[row, colors] / 3,
            rival_top[row, colors] / 10,
            opp[:, :, :3].sum(-1)[row, colors] / 3,
            (opp.sum(-1) > 0)[row, colors],
            jnp.broadcast_to(left, ids.shape),
            jnp.broadcast_to((board.sum(-1) > 0).mean(-1, keepdims=True), ids.shape),
        ],
        axis=-1,
    )
    return features.reshape(*shape, HAND_SIZE, -1)


class CardHead(nn.Module):
    minimal: bool = False

    @nn.compact
    def __call__(self, obs):
        features = card_features(obs, self.minimal)
        h = nn.relu(nn.Dense(32, name="shared")(features))
        # Zero residual at update 0 keeps the original random policy exactly.
        delta = nn.Dense(N_PLACE_TYPES, kernel_init=nn.initializers.zeros, name="placement")(h)
        return jnp.broadcast_to(delta[..., None], (*delta.shape, N_DRAW_SOURCES)).reshape(
            *obs.shape[:-1], N_ACTIONS
        )


def card_delta(params, obs):
    return CardHead(params["shared"]["kernel"].shape[0] == 1).apply({"params": params}, obs)
