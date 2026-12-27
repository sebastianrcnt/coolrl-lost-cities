"""Review a proposed move using only the acting player's information."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from lost_cities_jax.engine import current_hand_sorted, decode_action, legal_action_mask
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DRAW_DECK,
    N_ACTIONS,
    N_CARDS,
    N_DRAW_SOURCES,
    PLAY,
    State,
)


class Review(NamedTuple):
    corrected: jax.Array
    final_draw: jax.Array
    lost_points: jax.Array
    pile_draw: jax.Array
    newly_blocked: jax.Array


def review_action(state: State, action: jax.Array) -> Review:
    """Only improve round points conditional on taking the last deck card.

    A pile pickup blocked by this placement may be intentional denial.
    Leave it, ties, illegal inputs and all other decisions unchanged.
    """
    action = jnp.asarray(action, jnp.int32)
    mask = legal_action_mask(state)
    legal = (action >= 0) & (action < N_ACTIONS) & mask[action]
    hand = current_hand_sorted(state)
    colors, slots = divmod(hand, CARDS_PER_COLOR)
    ranks = jnp.maximum(slots - 1, 0)
    player = state.to_move
    lengths = state.col_len[player, colors].astype(jnp.int32)
    wagers = state.col_hs[player, colors].astype(jnp.int32)
    # An additional legal wager precedes all numbers and costs another 20.
    opening = jnp.where(slots < 3, -40, ranks - 20)
    gain = jnp.where(lengths == 0, opening, jnp.where(slots < 3, -20, ranks * (1 + wagers)))
    gain += 20 * (lengths == 7)
    gains = jnp.stack([gain, jnp.zeros_like(gain)], axis=1).reshape(-1)
    gains = jnp.where(mask[::N_DRAW_SOURCES], gains, jnp.iinfo(jnp.int32).min)
    best = jnp.argmax(gains)
    i, placement, source = decode_action(action)
    final = legal & (source == DRAW_DECK) & (state.draw_ptr == N_CARDS - 1)
    loss = jnp.where(final, gains[best] - gains[action // N_DRAW_SOURCES], 0)
    corrected = jnp.where(loss > 0, best * N_DRAW_SOURCES, action)

    pile = legal & (source != DRAW_DECK)
    color = jnp.maximum(source - 1, 0)
    slot = state.pile[color, jnp.maximum(state.pile_len[color] - 1, 0)] % CARDS_PER_COLOR
    top = state.col_top[player, color]
    playable = jnp.where(slot < 3, top == 0, slot - 1 > top)
    blocked = (
        pile
        & playable
        & (placement == PLAY)
        & (colors[i] == color)
        & (slots[i] >= 3)
        & (ranks[i] >= slot - 1)
    )
    return Review(corrected, final, loss, pile, blocked)
