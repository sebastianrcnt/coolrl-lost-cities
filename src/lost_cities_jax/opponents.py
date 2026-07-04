"""Pure-JAX static opponent policies for PPO diagnostics."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from lost_cities_jax.engine import current_hand_sorted, legal_action_mask
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    DRAW_DECK,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    PLAY,
    State,
)

ActionPolicy = Callable[[State, jax.Array, jax.Array], jax.Array]

ACTION_IDS = jnp.arange(N_ACTIONS, dtype=jnp.int32)
ACTION_HAND_SLOT = ACTION_IDS // 12
ACTION_PLACE_TYPE = (ACTION_IDS % 12) // 6
ACTION_DRAW_SOURCE = ACTION_IDS % 6


def policy_by_name(name: str) -> ActionPolicy:
    normalized = name.replace("-", "_")
    if normalized == "discard_only":
        return discard_only_action
    if normalized == "heuristic_balanced":
        return heuristic_balanced_action
    if normalized == "heuristic_cautious":
        return heuristic_cautious_action
    msg = f"unknown opponent policy: {name}"
    raise ValueError(msg)


def discard_only_action(state: State, player: jax.Array, rng: jax.Array) -> jax.Array:
    del player, rng
    mask = legal_action_mask(state)
    scores = (
        (ACTION_PLACE_TYPE == DISCARD).astype(jnp.float32) * 100.0
        + (ACTION_DRAW_SOURCE == DRAW_DECK).astype(jnp.float32) * 10.0
        - ACTION_IDS.astype(jnp.float32) * 1.0e-4
    )
    return _argmax_legal(mask, scores)


def heuristic_balanced_action(state: State, player: jax.Array, rng: jax.Array) -> jax.Array:
    del rng
    return _heuristic_action(state, player, cautious=False)


def heuristic_cautious_action(state: State, player: jax.Array, rng: jax.Array) -> jax.Array:
    del rng
    return _heuristic_action(state, player, cautious=True)


def random_legal_action(state: State, player: jax.Array, rng: jax.Array) -> jax.Array:
    del player
    mask = legal_action_mask(state)
    logits = jnp.where(mask, 0.0, -1.0e9)
    return jax.random.categorical(rng, logits).astype(jnp.int32)


def _heuristic_action(state: State, player: jax.Array, *, cautious: bool) -> jax.Array:
    player = player.astype(jnp.int32)
    mask = legal_action_mask(state)
    cards = current_hand_sorted(state, player).astype(jnp.int32)
    action_cards = cards[ACTION_HAND_SLOT]
    valid_card = action_cards < N_CARDS
    color = jnp.clip(action_cards // CARDS_PER_COLOR, 0, N_COLORS - 1)
    slot = action_cards % CARDS_PER_COLOR
    is_handshake = slot < 3
    rank = jnp.where(is_handshake, 0, slot - 1).astype(jnp.float32)

    col_top = state.col_top[player, color].astype(jnp.float32)
    col_len = state.col_len[player, color].astype(jnp.float32)
    col_hs = state.col_hs[player, color].astype(jnp.float32)
    is_open = col_len > 0

    if cautious:
        play_number_score = jnp.where(
            is_open,
            16.0 + rank * 2.5 - (rank - col_top - 1.0) * 0.25,
            rank * 2.0 - 8.0,
        )
        play_hs_score = 4.0 - col_hs * 0.75
        discard_score = 13.0 - rank * 1.2 - is_open.astype(jnp.float32) * 5.0
    else:
        play_number_score = jnp.where(
            is_open,
            14.0 + rank * 2.3 - (rank - col_top - 1.0) * 0.2,
            rank * 2.1 - 5.0,
        )
        play_hs_score = 8.0 - col_hs * 0.5
        discard_score = 12.0 - rank - is_open.astype(jnp.float32) * 4.0

    place_score = jnp.where(
        ACTION_PLACE_TYPE == PLAY,
        jnp.where(is_handshake, play_hs_score, play_number_score),
        discard_score,
    )
    draw_score = _draw_source_score(state, player, ACTION_DRAW_SOURCE)
    scores = jnp.where(valid_card, place_score + draw_score, -1.0e9)
    scores = scores - ACTION_IDS.astype(jnp.float32) * 1.0e-4
    return _argmax_legal(mask, scores)


def _draw_source_score(state: State, player: jax.Array, draw_source: jax.Array) -> jax.Array:
    deck_score = jnp.where(draw_source == DRAW_DECK, 1.0, 0.0)
    pile_color = jnp.clip(draw_source - 1, 0, N_COLORS - 1)
    pile_len = state.pile_len[pile_color].astype(jnp.int32)
    top_idx = jnp.maximum(pile_len - 1, 0)
    top_card = jnp.clip(state.pile[pile_color, top_idx].astype(jnp.int32), 0, N_CARDS - 1)
    slot = top_card % CARDS_PER_COLOR
    is_handshake = slot < 3
    rank = jnp.where(is_handshake, 0, slot - 1)
    color = top_card // CARDS_PER_COLOR
    col_top = state.col_top[player.astype(jnp.int32), color]
    can_play = jnp.where(is_handshake, col_top == 0, rank > col_top)
    pile_score = jnp.where(
        draw_source > 0,
        jnp.where(can_play & (pile_len > 0), 9.0 + rank.astype(jnp.float32), 0.5),
        0.0,
    )
    return deck_score + pile_score


def _argmax_legal(mask: jax.Array, scores: jax.Array) -> jax.Array:
    legal_scores = jnp.where(mask, scores, -1.0e9)
    return jnp.argmax(legal_scores).astype(jnp.int32)


__all__ = [
    "ActionPolicy",
    "discard_only_action",
    "heuristic_balanced_action",
    "heuristic_cautious_action",
    "policy_by_name",
    "random_legal_action",
]
