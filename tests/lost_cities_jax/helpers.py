from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import legal_action_mask, reset_from_order
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    LOC_P0_BOARD,
    N_CARDS,
    N_COLORS,
    State,
)


def hs(color: int, index: int = 0) -> int:
    return color * CARDS_PER_COLOR + index


def num(color: int, rank: int) -> int:
    return color * CARDS_PER_COLOR + rank + 1


def state_with_columns(
    p0_columns: list[list[int]],
    p1_columns: list[list[int]] | None = None,
) -> State:
    if p1_columns is None:
        p1_columns = [[] for _ in range(N_COLORS)]

    state = reset_from_order(jnp.arange(N_CARDS, dtype=jnp.int8))
    card_loc = jnp.zeros((N_CARDS,), dtype=jnp.int8)
    col_top = jnp.zeros((2, N_COLORS), dtype=jnp.int8)
    col_hs = jnp.zeros((2, N_COLORS), dtype=jnp.int8)
    col_len = jnp.zeros((2, N_COLORS), dtype=jnp.int8)

    for player, columns in enumerate([p0_columns, p1_columns]):
        for color, cards in enumerate(columns):
            if not cards:
                continue
            idx = jnp.asarray(cards, dtype=jnp.int32)
            card_loc = card_loc.at[idx].set(jnp.int8(LOC_P0_BOARD + player))
            slots = [card % CARDS_PER_COLOR for card in cards]
            ranks = [slot - 1 for slot in slots if slot >= 3]
            col_top = col_top.at[player, color].set(max(ranks, default=0))
            col_hs = col_hs.at[player, color].set(sum(slot < 3 for slot in slots))
            col_len = col_len.at[player, color].set(len(cards))

    return state._replace(
        card_loc=card_loc,
        col_top=col_top,
        col_hs=col_hs,
        col_len=col_len,
    )


def first_deck_draw_action(mask) -> int:
    values = np.asarray(mask, dtype=bool)
    for action, legal in enumerate(values):
        if legal and action % 6 == 0:
            return action
    raise AssertionError("no legal deck-draw action")


def assert_states_equal(left: State, right: State) -> None:
    for left_leaf, right_leaf in zip(
        jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right), strict=False
    ):
        np.testing.assert_array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


def random_legal_action(state: State, player: jax.Array, rng: jax.Array) -> jax.Array:
    del player
    mask = legal_action_mask(state)
    logits = jnp.where(mask, 0.0, -1.0e9)
    return jax.random.categorical(rng, logits).astype(jnp.int32)
