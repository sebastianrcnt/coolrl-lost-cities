"""Pure JAX rules engine for one round of two-player Lost Cities."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    DRAW_DECK,
    HAND_SIZE,
    INITIAL_DEAL,
    LOC_DECK,
    LOC_DISCARD,
    LOC_P0_BOARD,
    LOC_P0_HAND,
    MAX_PILE_SIZE,
    MAX_STEPS,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    NO_CARD,
    PLAY,
    State,
)


# The engine avoids sorts, gathers by card and scatters. On a GPU each of them is a
# separate kernel launch per ply, while comparisons and reductions fuse together.
_IDS = np.arange(N_CARDS)
_SLOT_RANKS = np.maximum(np.arange(CARDS_PER_COLOR) - 1, 0) * (np.arange(CARDS_PER_COLOR) >= 3)
_UP_TO = np.tri(N_CARDS, dtype=bool)


def reset(rng: jax.Array) -> State:
    """Return a freshly shuffled initial state."""

    deck_order = jax.random.permutation(rng, jnp.arange(N_CARDS, dtype=jnp.int32), axis=0).astype(
        jnp.int8
    )
    return reset_from_order(deck_order)


def reset_from_order(deck_order: jax.Array, first_player: jax.Array | int = 0) -> State:
    """Return an initial state using an explicit 60-card deck permutation.

    The first eight cards are dealt to player 0 and the next eight to player 1.
    The remaining cards are drawn in array order starting at ``draw_ptr == 16``.

    ``first_player`` moves first. Rounds two and three of a classic match are led
    by whoever is ahead on points, so the match layer sets this per round.
    """

    deck_order = jnp.asarray(deck_order, dtype=jnp.int8)
    dealt = deck_order[:INITIAL_DEAL].reshape((2, HAND_SIZE, 1)) == _IDS
    p0_hand, p1_hand = dealt.any(axis=1)
    card_loc = jnp.where(p1_hand, LOC_P0_HAND + 1, jnp.where(p0_hand, LOC_P0_HAND, LOC_DECK))
    card_loc = card_loc.astype(jnp.int8)

    return State(
        deck_order=deck_order,
        draw_ptr=jnp.asarray(INITIAL_DEAL, dtype=jnp.int32),
        card_loc=card_loc,
        hand_public=jnp.zeros((N_CARDS,), dtype=jnp.bool_),
        col_top=jnp.zeros((2, N_COLORS), dtype=jnp.int8),
        col_hs=jnp.zeros((2, N_COLORS), dtype=jnp.int8),
        col_len=jnp.zeros((2, N_COLORS), dtype=jnp.int8),
        pile=jnp.full((N_COLORS, MAX_PILE_SIZE), NO_CARD, dtype=jnp.int8),
        pile_len=jnp.zeros((N_COLORS,), dtype=jnp.int8),
        to_move=jnp.asarray(first_player, dtype=jnp.int8),
        just_discarded=jnp.asarray(NO_CARD, dtype=jnp.int8),
        step_count=jnp.asarray(0, dtype=jnp.int32),
        done=jnp.asarray(False),
    )


def decode_action(action: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    action = jnp.asarray(action, dtype=jnp.int32)
    hand_slot = action // (2 * 6)
    rem = action % (2 * 6)
    place_type = rem // 6
    draw_source = rem % 6
    return hand_slot, place_type, draw_source


def current_hand_sorted(state: State, player: jax.Array | int | None = None) -> jax.Array:
    """Return the selected player's hand as sorted card ids, padded with 60."""

    if player is None:
        player = state.to_move
    player = jnp.asarray(player, dtype=jnp.int32)
    in_hand = state.card_loc.astype(jnp.int32) == LOC_P0_HAND + player
    # held[c] counts hand cards with id <= c, so the card in sorted slot s is the
    # number of ids with held <= s. Missing slots count all 60 ids: UNKNOWN_CARD.
    held = jnp.sum(in_hand & _UP_TO, axis=1, dtype=jnp.int32)
    return jnp.sum(held <= np.arange(HAND_SIZE)[:, None], axis=1, dtype=jnp.int32)


def legal_action_mask(state: State) -> jax.Array:
    """Return the 96-bit legal action mask for ``state.to_move``.

    Illegal actions are masked out before placement and draw are considered as a
    single atomic action. In particular, discarding to a color and then drawing
    from that same discard pile is illegal because the top card would be the
    just-discarded card.
    """

    player = state.to_move.astype(jnp.int32)
    cards = current_hand_sorted(state, player).astype(jnp.int32)
    valid_card = cards < N_CARDS
    color = cards // CARDS_PER_COLOR
    safe_color = jnp.clip(color, 0, N_COLORS - 1)
    slot = cards % CARDS_PER_COLOR
    is_handshake = slot < 3
    rank = jnp.where(is_handshake, 0, slot - 1)

    top_for_card = state.col_top[player, safe_color].astype(jnp.int32)
    play_legal = valid_card & jnp.where(is_handshake, top_for_card == 0, rank > top_for_card)
    discard_legal = valid_card
    place_legal = jnp.stack([play_legal, discard_legal], axis=1)

    src_colors = jnp.arange(N_COLORS, dtype=jnp.int32)
    pre_len = state.pile_len.astype(jnp.int32)
    pre_top_idx = jnp.maximum(pre_len - 1, 0)
    pre_top = jnp.where(
        pre_len > 0,
        state.pile[src_colors, pre_top_idx].astype(jnp.int32),
        NO_CARD,
    )

    place_types = jnp.arange(2, dtype=jnp.int32)
    is_discard_place = place_types == DISCARD
    same_discard_pile = is_discard_place[None, :, None] & (
        safe_color[:, None, None] == src_colors[None, None, :]
    )
    after_len = pre_len[None, None, :] + same_discard_pile.astype(jnp.int32)
    after_top = jnp.where(same_discard_pile, cards[:, None, None], pre_top[None, None, :])
    just_discarded = jnp.where(
        is_discard_place[None, :, None],
        cards[:, None, None],
        state.just_discarded.astype(jnp.int32),
    )
    pile_draw_legal = (after_len > 0) & (after_top != just_discarded)
    deck_draw_legal = jnp.ones((HAND_SIZE, 2, 1), dtype=jnp.bool_)
    draw_legal = jnp.concatenate([deck_draw_legal, pile_draw_legal], axis=2)

    mask = (place_legal[:, :, None] & draw_legal).reshape((N_ACTIONS,))
    return mask & ~state.done


def step(state: State, action: jax.Array) -> tuple[State, jax.Array, jax.Array]:
    """Apply one atomic place+draw action.

    Illegal actions are defined as a no-op with zero reward. Done states are
    also no-op states, which keeps vmapped batches stable when games finish at
    different plies. Training code is expected to prevent illegal actions by
    sampling from ``legal_action_mask``.
    """

    action = jnp.asarray(action, dtype=jnp.int32)
    in_range = (action >= 0) & (action < N_ACTIONS)
    safe_action = jnp.clip(action, 0, N_ACTIONS - 1)
    mask = legal_action_mask(state)
    is_legal = in_range & mask[safe_action]

    proposed = _apply_legal_step(state, safe_action)
    next_state = jax.tree_util.tree_map(
        lambda new, old: jnp.where(is_legal, new, old), proposed, state
    )
    terminal_reward = board_score(proposed)
    reward = jnp.where(
        is_legal & proposed.done, terminal_reward, jnp.zeros((2,), dtype=jnp.float32)
    )
    return next_state, reward, next_state.done


def _apply_legal_step(state: State, action: jax.Array) -> State:
    hand_slot, place_type, draw_source = decode_action(action)
    player = state.to_move.astype(jnp.int32)
    next_player = (1 - player).astype(jnp.int8)
    hand_loc = (LOC_P0_HAND + player).astype(jnp.int8)
    board_loc = (LOC_P0_BOARD + player).astype(jnp.int8)

    hand = current_hand_sorted(state, player)
    raw_card = hand[hand_slot].astype(jnp.int32)
    card = jnp.clip(raw_card, 0, N_CARDS - 1)
    color = card // CARDS_PER_COLOR
    slot = card % CARDS_PER_COLOR
    is_handshake = slot < 3
    rank = (slot - 1).astype(jnp.int8)
    is_play = place_type == PLAY
    is_discard = place_type == DISCARD

    placed_loc = jnp.where(is_play, board_loc, jnp.int8(LOC_DISCARD)).astype(jnp.int8)
    is_card = _IDS == card
    card_loc = jnp.where(is_card, placed_loc, state.card_loc)
    hand_public = state.hand_public & ~is_card

    is_color = np.arange(N_COLORS) == color
    played = is_play & (np.arange(2)[:, None] == player) & is_color
    col_len = state.col_len + played.astype(jnp.int8)
    col_hs = state.col_hs + (played & is_handshake).astype(jnp.int8)
    col_top = jnp.where(played & ~is_handshake, rank, state.col_top)

    discarded = is_discard & is_color
    pile_slots = np.arange(MAX_PILE_SIZE)
    pile_push = discarded[:, None] & (pile_slots == state.pile_len[:, None])
    pile = jnp.where(pile_push, card.astype(jnp.int8), state.pile)
    pile_len = state.pile_len + discarded.astype(jnp.int8)

    is_deck_draw = draw_source == DRAW_DECK
    draw_src = jnp.clip(draw_source - 1, 0, N_COLORS - 1)
    safe_ptr = jnp.minimum(state.draw_ptr, N_CARDS - 1)
    deck_card = state.deck_order[safe_ptr].astype(jnp.int32)
    pile_draw_len = pile_len[draw_src].astype(jnp.int32)
    pile_top_idx = jnp.maximum(pile_draw_len - 1, 0)
    pile_card = jnp.clip(pile[draw_src, pile_top_idx].astype(jnp.int32), 0, N_CARDS - 1)
    drawn_card = jnp.where(is_deck_draw, deck_card, pile_card).astype(jnp.int32)

    is_drawn = _IDS == drawn_card
    card_loc = jnp.where(is_drawn, hand_loc, card_loc)
    hand_public = jnp.where(is_drawn, ~is_deck_draw, hand_public)

    is_source = ~is_deck_draw & (np.arange(N_COLORS) == draw_src)
    pile_pop = is_source[:, None] & (pile_slots == pile_top_idx)
    pile = jnp.where(pile_pop, jnp.int8(NO_CARD), pile)
    pile_len = pile_len - is_source.astype(jnp.int8)

    draw_ptr = state.draw_ptr + jnp.where(is_deck_draw, 1, 0).astype(jnp.int32)
    step_count = state.step_count + 1
    natural_done = is_deck_draw & (draw_ptr >= N_CARDS)
    forced_done = step_count >= MAX_STEPS
    done = natural_done | forced_done

    return State(
        deck_order=state.deck_order,
        draw_ptr=draw_ptr,
        card_loc=card_loc,
        hand_public=hand_public,
        col_top=col_top,
        col_hs=col_hs,
        col_len=col_len,
        pile=pile,
        pile_len=pile_len,
        to_move=next_player,
        just_discarded=jnp.asarray(NO_CARD, dtype=jnp.int8),
        step_count=step_count,
        done=done,
    )


def board_score(state: State) -> jax.Array:
    """Score the currently played boards for both players."""
    return expedition_scores(state).sum(axis=-1).astype(jnp.float32)


def expedition_scores(state: State) -> jax.Array:
    """Signed points by player and color, including wagers and bonuses."""

    loc = state.card_loc.astype(jnp.int32).reshape((1, N_COLORS, CARDS_PER_COLOR))
    on_board = loc == LOC_P0_BOARD + np.arange(2)[:, None, None]
    rank_sum = jnp.sum(jnp.where(on_board, _SLOT_RANKS, 0), axis=-1, dtype=jnp.int32)
    length = state.col_len.astype(jnp.int32)
    base = (rank_sum - 20) * (1 + state.col_hs.astype(jnp.int32))
    bonus = jnp.where(length >= 8, 20, 0)
    return jnp.where(length > 0, base + bonus, 0)


def score(state: State) -> jax.Array:
    """Final round score. This intentionally matches ``board_score``."""

    return board_score(state)


__all__ = [
    "current_hand_sorted",
    "decode_action",
    "legal_action_mask",
    "reset",
    "reset_from_order",
    "step",
    "score",
    "board_score",
]
