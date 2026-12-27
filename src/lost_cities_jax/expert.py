"""Original JAX Expert heuristic for evaluation. Prefers three expeditions without a hard cap."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from lost_cities_jax.action_review import review_action
from lost_cities_jax.engine import board_score, current_hand_sorted, legal_action_mask
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DECK_DRAWS,
    DRAW_DECK,
    LOC_DISCARD,
    LOC_P0_BOARD,
    LOC_P0_HAND,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
    PLAY,
    State,
)


@dataclass(frozen=True)
class HeuristicExpertConfig:
    target_open_colors: int = 3
    fourth_color_margin: float = 38.0
    extra_color_margin: float = 58.0
    base_open_threshold: float = 12.0
    late_open_threshold: float = 26.0
    future_inflow_scale: float = 0.16
    handshake_risk_weight: float = 0.85
    open_value_scale: float = 1.15
    followup_base: float = 44.0
    followup_rank_weight: float = 2.4
    followup_gap_penalty: float = 8.0
    hs_followup_base: float = 22.0
    new_open_base: float = 18.0
    play_bias: float = 8.0
    defensive_sacrifice_bonus: float = 0.0
    discard_base: float = 20.0
    discard_rank_penalty: float = 1.05
    discard_own_open_penalty: float = 16.0
    discard_own_potential_penalty: float = 0.42
    denial_immediate_penalty: float = 24.0
    denial_near_penalty: float = 8.0
    denial_hs_multiplier: float = 0.8
    deck_draw_base: float = 4.5
    clock_draw_weight: float = 3.0
    useful_pile_draw_base: float = 13.0
    useful_pile_draw_rank_weight: float = 1.0
    useless_pile_draw_penalty: float = 36.0


def expert_action(state: State) -> jax.Array:
    """Choose a legal action for the player to move, using only their view of the round."""
    cfg = HeuristicExpertConfig()
    player = state.to_move.astype(jnp.int32)
    ids = jnp.arange(N_ACTIONS, dtype=jnp.int32)
    hand_slot = ids // (N_PLACE_TYPES * N_DRAW_SOURCES)
    place_type = ids // N_DRAW_SOURCES % N_PLACE_TYPES
    draw_source = ids % N_DRAW_SOURCES
    opponent = 1 - player
    mask = legal_action_mask(state)
    hand = current_hand_sorted(state, player).astype(jnp.int32)
    action_cards = hand[hand_slot]
    valid_card = action_cards < N_CARDS
    safe_cards = jnp.clip(action_cards, 0, N_CARDS - 1)
    color = safe_cards // CARDS_PER_COLOR
    slot = safe_cards % CARDS_PER_COLOR
    is_handshake = slot < 3
    rank_i = jnp.where(is_handshake, 0, slot - 1)
    rank = rank_i.astype(jnp.float32)

    hand_numeric_sum, hand_hs, hand_high_count = _hand_color_features(hand)
    unseen_numeric = _unseen_numeric_sum(state, player)
    deck_frac = (N_CARDS - state.draw_ptr).astype(jnp.float32) / DECK_DRAWS
    future_inflow = unseen_numeric * deck_frac * cfg.future_inflow_scale
    multiplier = 1.0 + hand_hs
    hand_total = hand_numeric_sum + future_inflow
    downside = jnp.maximum(20.0 - hand_numeric_sum, 0.0)
    open_value = (
        (hand_total - 20.0) * multiplier
        - downside * (1.0 + hand_hs * cfg.handshake_risk_weight)
        + hand_high_count * 2.5
    )

    progress = (state.draw_ptr - 16).astype(jnp.float32) / DECK_DRAWS
    active_colors = jnp.sum(state.col_len[player] > 0).astype(jnp.float32)
    open_threshold = (
        cfg.base_open_threshold
        + progress * cfg.late_open_threshold
        + jnp.maximum(active_colors - 2.0, 0.0) * 9.0
    )
    color_open_value = open_value[color]
    concentration_margin = jnp.where(
        active_colors < cfg.target_open_colors,
        0.0,
        jnp.where(active_colors < 4.0, cfg.fourth_color_margin, cfg.extra_color_margin),
    )
    ev_open_allowed = color_open_value > (open_threshold + concentration_margin)
    tempo_open_allowed = (
        (active_colors < cfg.target_open_colors)
        & ~is_handshake
        & (rank >= 3.0)
        & (rank <= 6.0)
        & (color_open_value > -4.0)
    )
    fourth_tempo_allowed = (
        (active_colors < 4.0) & ~is_handshake & (rank >= 8.0) & (color_open_value > 8.0)
    )
    open_allowed = ev_open_allowed | tempo_open_allowed | fourth_tempo_allowed
    hs_open_allowed = (
        open_allowed
        & (hand_numeric_sum[color] >= 18.0)
        & (hand_numeric_sum[color] + future_inflow[color] > 28.0)
        & (progress < 0.55)
    )
    hs_followup_allowed = (
        (hand_numeric_sum[color] >= 18.0)
        & (hand_numeric_sum[color] + future_inflow[color] > 28.0)
        & (progress < 0.55)
    )

    top = state.col_top[player, color].astype(jnp.float32)
    hs_count = state.col_hs[player, color].astype(jnp.float32)
    gap = jnp.maximum(rank - top - 1.0, 0.0)
    followup_number_score = (
        cfg.followup_base
        + rank * cfg.followup_rank_weight
        - gap * cfg.followup_gap_penalty
        + jnp.maximum(color_open_value, -12.0) * 0.12
    )
    followup_hs_score = (
        cfg.hs_followup_base
        + jnp.maximum(color_open_value, -10.0) * 0.10
        - hs_count * 4.0
        - progress * 10.0
    )
    new_open_number_score = (
        cfg.new_open_base + color_open_value * cfg.open_value_scale - rank * 0.35
    )
    new_open_hs_score = (
        cfg.new_open_base - 14.0 + color_open_value * 0.9 + hand_hs[color] * 1.0 - progress * 8.0
    )

    own_open = state.col_len[player, color] > 0
    discard_danger = _discard_danger(state, opponent, safe_cards, cfg)
    defensive_sacrifice = (
        (discard_danger > 22.0)
        & ~own_open
        & (active_colors < cfg.target_open_colors)
        & (rank_i <= 5)
        & (color_open_value > -18.0)
    )
    new_color_allowed = jnp.where(is_handshake, hs_open_allowed, open_allowed)
    play_score = jnp.where(
        own_open,
        jnp.where(
            is_handshake,
            jnp.where(hs_followup_allowed, followup_hs_score, -60.0),
            followup_number_score,
        ),
        jnp.where(
            new_color_allowed | defensive_sacrifice,
            jnp.where(is_handshake, new_open_hs_score, new_open_number_score),
            -60.0,
        ),
    )
    play_score = jnp.where(
        defensive_sacrifice, play_score + cfg.defensive_sacrifice_bonus, play_score
    )

    discard_score = (
        cfg.discard_base
        - rank * cfg.discard_rank_penalty
        - own_open.astype(jnp.float32) * cfg.discard_own_open_penalty
        - jnp.maximum(color_open_value, 0.0) * cfg.discard_own_potential_penalty
        - discard_danger
    )
    discard_score = jnp.where(is_handshake, discard_score - 5.0, discard_score)

    place_score = jnp.where(place_type == PLAY, play_score + cfg.play_bias, discard_score)
    draw_score = _expert_draw_score(state, player, draw_source, open_value, cfg)
    scores = jnp.where(valid_card, place_score + draw_score, -1.0e9)
    scores = scores - ids.astype(jnp.float32) * 1.0e-4
    return _argmax_legal(mask, scores)


def expert_v2_action(state: State) -> jax.Array:
    """Keep v1's expedition and draw, playing the lowest legal number first."""
    action = expert_action(state)
    hand = current_hand_sorted(state).astype(jnp.int32)
    slot = action // (N_PLACE_TYPES * N_DRAW_SOURCES)
    card = hand[slot]
    lower = (
        (hand // CARDS_PER_COLOR == card // CARDS_PER_COLOR)
        & (hand % CARDS_PER_COLOR >= 3)
        & (hand < card)
        & legal_action_mask(state)[:: N_PLACE_TYPES * N_DRAW_SOURCES]
    )
    replace = (action // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY) & lower.any()
    first = jnp.argmax(lower) * N_PLACE_TYPES * N_DRAW_SOURCES + action % N_DRAW_SOURCES
    return jnp.where(replace, first, action).astype(jnp.int32)


def expert_v4_action(state: State) -> jax.Array:
    """Preserve v3 except for strictly better placements on its final deck draw."""
    return review_action(state, expert_v3_action(state)).corrected


def expert_play_conditions(color, rank, playable, opened, remaining):
    """Return number sums, spare turns and per-card eligibility before v3/v4 scoring."""
    wager = rank == 0
    suit = jnp.arange(N_COLORS)
    numbers = (color[:, None] == suit) & (playable & ~wager)[:, None]
    sums = (numbers * rank[:, None]).sum(0)
    counts = numbers.sum(0)
    lowest = jnp.where(numbers, rank[:, None], 11).min(0)

    # With both players drawing from deck, how many uncommitted turns remain?
    spare = (remaining + 1) // 2 - (counts * opened).sum()
    viable = sums * DECK_DRAWS >= 20 * DECK_DRAWS - 6 * remaining
    ready = opened | (viable & (counts <= spare))
    can_invest = (sums[color] * DECK_DRAWS >= 20 * DECK_DRAWS - 12 * remaining) & (
        spare >= jnp.where(opened[color], 1, counts[color] + 1)
    )

    eligible = jnp.where(wager, can_invest, (lowest[color] == rank) & ready[color])
    return sums, spare, eligible


def expert_v3_action(state: State, *, delay_high: bool = True) -> jax.Array:
    """Reserve turns for cards in hand. All scores use units of 1/120 for exact JS parity."""
    me = state.to_move.astype(jnp.int32)
    hand = current_hand_sorted(state).astype(jnp.int32)
    color = hand // CARDS_PER_COLOR
    slot = hand % CARDS_PER_COLOR
    rank = jnp.where(slot < 3, 0, slot - 1)
    wager = rank == 0
    remaining = N_CARDS - state.draw_ptr.astype(jnp.int32)
    top = state.col_top[me].astype(jnp.int32)
    opened = state.col_len[me] > 0
    bets = state.col_hs[me].astype(jnp.int32)
    playable = (rank > top[color]) | (wager & (top[color] == 0))
    suit = jnp.arange(N_COLORS)
    sums, spare, eligible = expert_play_conditions(color, rank, playable, opened, remaining)

    # Price the opportunity to fill gaps. The penalty disappears near the end.
    gap = jnp.maximum(rank - top[color] - 1, 0)
    time = jnp.clip(remaining - 4, 0, 24) if delay_high else 0
    urgency = jnp.where(spare <= 0, 80, 0)
    play = 120 * (27 + jnp.where(opened[color], urgency + 3 * bets[color], -4))
    play -= 216 * rank + 5 * time * (8 * gap + 2 * rank)
    play = jnp.where(eligible, jnp.where(wager, 50 * 120, play), -500 * 120)

    # Prefer dead cards, unless handing them over helps the opponent.
    rival_top = state.col_top[1 - me, color].astype(jnp.int32)
    multiplier = 1 + state.col_hs[1 - me, color].astype(jnp.int32)
    danger = jnp.where(rank > rival_top, rank * multiplier, 0)
    danger += jnp.where(wager & (rival_top == 0), 5, 0)
    keep = jnp.where(wager, 240 + 30 * sums[color], 168 * rank + 42 * sums[color])
    discard = -480 * danger - jnp.where(playable, keep, -600)
    discard -= jnp.where(opened[color] & playable & ~wager, 60 * 120, 0)

    # Only pick up numbers for existing expeditions.
    pile = state.pile[suit, jnp.maximum(state.pile_len - 1, 0)].astype(jnp.int32)
    pile_slot = pile % CARDS_PER_COLOR
    value = jnp.where(pile_slot < 3, 0, pile_slot - 1)
    useful = (value > top) & opened & (remaining > 1)
    draw = jnp.where(useful, 180 * value + 240, -30 * 120)
    draws = jnp.concatenate([jnp.zeros(1, dtype=jnp.int32), draw])
    scores = jnp.stack([play, discard], axis=1)[:, :, None] + draws
    return _argmax_legal(legal_action_mask(state), scores.reshape(-1))


def _hand_color_features(hand: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    valid = hand < N_CARDS
    safe = jnp.clip(hand, 0, N_CARDS - 1)
    colors = safe // CARDS_PER_COLOR
    slots = safe % CARDS_PER_COLOR
    is_hs = (slots < 3) & valid
    ranks = jnp.where((slots >= 3) & valid, slots - 1, 0).astype(jnp.float32)
    numeric_sum = []
    hs_count = []
    high_count = []
    for color in range(N_COLORS):
        in_color = colors == color
        numeric_sum.append(jnp.sum(jnp.where(in_color, ranks, 0.0)))
        hs_count.append(jnp.sum(jnp.where(in_color & is_hs, 1.0, 0.0)))
        high_count.append(jnp.sum(jnp.where(in_color & (ranks >= 7.0), 1.0, 0.0)))
    return jnp.stack(numeric_sum), jnp.stack(hs_count), jnp.stack(high_count)


def _unseen_numeric_sum(state: State, player: jax.Array) -> jax.Array:
    ids = jnp.arange(N_CARDS, dtype=jnp.int32)
    colors = ids // CARDS_PER_COLOR
    slots = ids % CARDS_PER_COLOR
    ranks = jnp.where(slots >= 3, slots - 1, 0).astype(jnp.float32)
    loc = state.card_loc.astype(jnp.int32)
    visible = (
        (loc == LOC_DISCARD)
        | (loc == LOC_P0_BOARD)
        | (loc == (LOC_P0_BOARD + 1))
        | (loc == (LOC_P0_HAND + player.astype(jnp.int32)))
    )
    visible = visible | state.hand_public
    unseen_sum = []
    for color in range(N_COLORS):
        unseen_sum.append(jnp.sum(jnp.where((colors == color) & ~visible, ranks, 0.0)))
    return jnp.stack(unseen_sum)


def _discard_danger(
    state: State, opponent: jax.Array, card: jax.Array, cfg: HeuristicExpertConfig
) -> jax.Array:
    color = card // CARDS_PER_COLOR
    slot = card % CARDS_PER_COLOR
    is_hs = slot < 3
    rank = jnp.where(is_hs, 0, slot - 1)
    opp_top = state.col_top[opponent, color].astype(jnp.int32)
    opp_len = state.col_len[opponent, color].astype(jnp.int32)
    opp_hs = state.col_hs[opponent, color].astype(jnp.float32)
    immediate = jnp.where(is_hs, opp_top == 0, (opp_len > 0) & (rank > opp_top))
    near = jnp.where(is_hs, opp_top == 0, rank > opp_top)
    multiplier = 1.0 + opp_hs * cfg.denial_hs_multiplier
    return (
        immediate.astype(jnp.float32) * cfg.denial_immediate_penalty * multiplier
        + (~immediate & near).astype(jnp.float32) * cfg.denial_near_penalty * multiplier
    )


def _expert_draw_score(
    state: State,
    player: jax.Array,
    draw_source: jax.Array,
    open_value: jax.Array,
    cfg: HeuristicExpertConfig,
) -> jax.Array:
    scores = board_score(state)
    opponent = 1 - player.astype(jnp.int32)
    score_diff = scores[player.astype(jnp.int32)] - scores[opponent]
    ahead = jnp.tanh(score_diff / 40.0)
    deck_score = jnp.where(
        draw_source == DRAW_DECK,
        cfg.deck_draw_base + ahead * cfg.clock_draw_weight,
        0.0,
    )

    pile_color = jnp.clip(draw_source - 1, 0, N_COLORS - 1)
    pile_len = state.pile_len[pile_color].astype(jnp.int32)
    top_idx = jnp.maximum(pile_len - 1, 0)
    top_card = jnp.clip(state.pile[pile_color, top_idx].astype(jnp.int32), 0, N_CARDS - 1)
    slot = top_card % CARDS_PER_COLOR
    is_hs = slot < 3
    rank = jnp.where(is_hs, 0, slot - 1)
    color = top_card // CARDS_PER_COLOR
    own_top = state.col_top[player.astype(jnp.int32), color].astype(jnp.int32)
    own_open = state.col_len[player.astype(jnp.int32), color] > 0
    can_play_open = jnp.where(is_hs, own_top == 0, rank > own_top)
    worth_opening = open_value[color] > 18.0
    high_rank_plan = (~is_hs) & (rank >= 7) & (open_value[color] > -4.0)
    useful = (pile_len > 0) & can_play_open & (own_open | worth_opening | high_rank_plan)
    pile_score = jnp.where(
        draw_source > 0,
        jnp.where(
            useful,
            cfg.useful_pile_draw_base
            + rank.astype(jnp.float32) * cfg.useful_pile_draw_rank_weight
            - ahead * cfg.clock_draw_weight,
            -cfg.useless_pile_draw_penalty,
        ),
        0.0,
    )
    return deck_score + pile_score


def _argmax_legal(mask: jax.Array, scores: jax.Array) -> jax.Array:
    legal_scores = jnp.where(mask, scores, -1.0e9)
    return jnp.argmax(legal_scores).astype(jnp.int32)
