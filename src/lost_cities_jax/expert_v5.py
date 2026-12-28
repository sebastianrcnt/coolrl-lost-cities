"""Expert V5: rule-based placement scores and information-set rollouts.

The scoring coefficients were tuned on development games against the Card Head
PPO3000 policy. Neither candidate selection nor simulated play needs a network.
All scores and simulation results use the current round only.
"""

import jax
import jax.numpy as jnp

from lost_cities_jax.action_review import play_deltas
from lost_cities_jax.engine import (
    _apply_legal_step,
    board_score,
    current_hand_sorted,
    legal_action_mask,
)
from lost_cities_jax.types import State


def _scores(state: State) -> jax.Array:
    """Rank legal placements and draws. The same greedy rule plays both sides in simulations."""
    me = state.to_move.astype(jnp.int32)
    hand = current_hand_sorted(state).astype(jnp.int32)
    color = hand // 12
    rank = jnp.where(hand % 12 < 3, 0, hand % 12 - 1)
    wager = rank == 0
    colors = jnp.arange(5)
    top = state.col_top[me].astype(jnp.int32)
    length = state.col_len[me].astype(jnp.int32)
    bets_played = state.col_hs[me].astype(jnp.int32)
    rival_top = state.col_top[1 - me].astype(jnp.int32)
    rival_bets = state.col_hs[1 - me].astype(jnp.int32)
    opened = length > 0
    valid = (rank > top[color]) | (wager & (top[color] == 0))
    match = (colors[:, None] == color) & valid
    sums = (match * rank).sum(1)
    count = (match & ~wager).sum(1)
    held_bets = (match & wager).sum(1)
    low = jnp.where(match & ~wager, rank, 11).min(1)
    remaining = 60 - state.draw_ptr.astype(jnp.int32)
    early = jnp.clip((remaining - 2) / 35.0, 0.0, 1.0)
    turns = (remaining + 1) // 2
    spare = turns - (count * opened).sum()
    # Estimate the numeric points still available. Stock and private rival cards
    # are a single pool. Public pickups are outside that pool.
    loc = state.card_loc.reshape(5, 12)[:, 3:]
    unknown = (loc == 0) | ((loc == 2 - me) & ~state.hand_public.reshape(5, 12)[:, 3:])
    ranks = jnp.arange(2, 11)
    hidden = (unknown * ranks).sum(1)
    frac = remaining / (remaining + 8.0)
    inflow = hidden * 0.39 * frac
    ev = sums + inflow
    big = (match & (rank >= 8)).sum(1)
    strong = big * -0.18 + 0.66 * jnp.maximum(0, (match.sum(1) - 3))
    prospect = ev + 3.67 * early - 24.52
    allbets = (state.card_loc.reshape(5, 12)[:, :3] == 1 + me).sum(1)
    available_bets = bets_played + allbets
    rich = jnp.maximum(0, match.sum(1) + length - 4)
    quality = -0.93 * (count - 2) + 0.61 * (available_bets - 1) - 1.03 * rich + 0.25 * (big - 1)
    quality += 1.28 * jnp.maximum(0, bets_played - 1)
    quality -= 4.75 * jnp.maximum(0, 2 - count)
    quality -= 0.57 * (rival_top == 0)
    # Charge skipped unseen ranks while there is time to collect them.
    extra = jnp.maximum(0, rank[:, None] - ranks)
    lost = unknown[color] & (extra > 0) & (ranks > top[color, None])
    missed = (lost * ranks).sum(1)
    investment = ev - 26.32 + 6.95 * early + strong + quality
    patience = jnp.clip((spare + 0.5) * 0.33, 0, 1) * jnp.clip((remaining - 2) / 10.0, 0.0, 1.0)
    score = 10.85 - 0.99 * bets_played[color] + 20.44 * (length[color] == 7)
    score -= patience * (-1.33 * rank + 2.09 * missed * (1 + 0.4 * bets_played[color]))
    score -= patience * (7.42 * (rank >= 8) - 5.74 * (rank >= 6))
    score += 2.03 * (1 - patience) * rank * (1 + bets_played[color])
    score += 10.79 * ((top[color] == 0) & (bets_played[color] == 0)) * early
    score += 3.72 * ((top[color] == 0) & (bets_played[color] > 0)) * early
    score -= 2.38 * ((top[color] == 0) & (held_bets[color] > 0)) * early
    score -= 13.47 * (top[color] == 0) * early
    score = jnp.where(
        opened[color], score, score + 4.47 * jnp.minimum(2.0, prospect[color]) - 16.58
    )
    score += 1.94 * jnp.clip((remaining - 6) / 18.0, 0.0, 1.0) * (rank >= 8)
    play = jnp.where(wager, -2.51 + 4.47 * investment[color] + 6.18 * bets_played[color], score)
    eligible = jnp.where(
        wager,
        (count[color] < turns) & (sums[color] > 0),
        (rank == low[color]) & (opened[color] | (count[color] <= turns)),
    )
    play = jnp.where(eligible, play, -1000.0)
    # A discard is expensive when the rival can multiply its value.
    danger = jnp.where(
        rank > rival_top[color],
        rank * (1 + 0.51 * rival_bets[color]),
        jnp.where(wager & (rival_top[color] == 0), 6.87, 0),
    )
    danger += 2.46 * (state.col_len[1 - me, color] >= 5) * (rank > rival_top[color])
    danger *= jnp.where(state.col_len[1 - me, color] > 0, 1.0, 0.84)
    keep = jnp.where(wager, 8.05 + 0.87 * investment[color], 1.32 * rank + 0.87 * prospect[color])
    discard = (
        jnp.where(valid, -jnp.maximum(-5.0, keep) - 70 * (opened[color] & ~wager), -1.11)
        - 4.89 * danger
    )
    discard -= 1.17 * valid * wager * early
    discard += 3.27 * valid * (rank <= 4) * ~wager * (bets_played[color] == 0)
    discard += -2.5 * (~opened[color] & ~wager) + 3.16 * (~valid & wager)
    discard -= (
        6.12 * (rank >= 7)
        - 0.44 * valid * sums[color] * ~opened[color]
        - 1.49 * bets_played[color] * valid
    )
    discard += 4.34 * jnp.clip((remaining - 5) / 15.0, 0.0, 1.0)
    # With at most two stock cards, prefer immediate points.
    delta, _ = play_deltas(state, hand)
    play = jnp.where(remaining <= 2, delta, play)
    discard = jnp.where(remaining <= 2, -0.001 * danger, discard)
    # Score the draw separately, then account for a placement blocking that draw.
    pile = state.pile[colors, jnp.maximum(0, state.pile_len.astype(jnp.int32) - 1)].astype(
        jnp.int32
    )
    pile_rank = jnp.where(pile % 12 < 3, 0, pile % 12 - 1)
    ok = (pile_rank > top) & (opened | ((prospect + pile_rank >= 0) & (count >= 1)))
    worth = pile_rank * (1 + 1.5 * bets_played) + 20.44 * (length + count >= 7) + 2.14 * opened
    drawscore = jnp.where(ok, worth - 5.35 - 2.73 * early, -100.0)
    drawscore = jnp.where(
        (pile_rank == 0) & (top == 0) & (sums > 0),
        investment - 2.9 - 1.78 * early + 2.08 * bets_played - 1.11 * count,
        drawscore,
    )
    drawscore += 5.63 * (spare <= 0)
    drawscore -= 0.98 * (top == 0) * (pile_rank > 0)
    drawscore += 4.81 * (length + count >= 6) * (pile_rank > top)
    drawscore -= 0.14 * (rival_bets > 0) * (pile_rank > rival_top)
    excess = jnp.maximum(0, -spare)
    drawscore -= 3.67 * excess
    drawscore = jnp.where(remaining <= 4, jnp.where(spare < 0, 3.19, -80.0), drawscore)
    scores = jnp.stack([play, discard], 1)[:, :, None] + jnp.concatenate([jnp.zeros(1), drawscore])
    conflict = (colors == color[:, None]) & ~wager[:, None] & (rank[:, None] >= pile_rank)
    scores = scores.at[:, 0, 1:].add(-50 * conflict)
    return jnp.where(legal_action_mask(state), scores.ravel(), -1e6)


def _sample_board(state: State, key: jax.Array) -> State:
    """Replace the entire stock and the rival's private cards using public evidence."""
    rival = 1 - state.to_move
    unseen = (state.card_loc == 0) | ((state.card_loc == 1 + rival) & ~state.hand_public)
    card = jnp.arange(60)
    rank = jnp.maximum(card % 12 - 1, 0)
    color = card // 12
    wager = card % 12 < 3
    top = state.col_top[rival, color]
    can_play = jnp.where(wager, top == 0, rank > top)
    # Late in a round, expect higher playable numbers to be held back,
    # especially in expeditions where the rival has invested.
    progress = (state.draw_ptr - 16) / 44.0
    retention = jnp.where(wager, -0.3, jnp.where(can_play, (rank - 6) * 0.32, -0.5))
    retention += jnp.where(can_play & (state.col_hs[rival, color] > 0), 0.25, 0)
    priority = jax.random.gumbel(key, (60,)) - retention * progress
    order = jnp.argsort(jnp.where(unseen, priority, -jnp.inf), descending=True)
    # Only the suffix starting at draw_ptr is drawn. The remaining unseen
    # IDs go into the rival hand, keeping all known pickups in place.
    deck = order[(jnp.arange(60) - state.draw_ptr) % 60].astype(jnp.int8)
    in_stock = jnp.argsort(order) < 60 - state.draw_ptr
    loc = jnp.where(unseen, jnp.where(in_stock, 0, 1 + rival), state.card_loc).astype(jnp.int8)
    return state._replace(deck_order=deck, card_loc=loc)


def _simulate(board: State, action: jax.Array) -> jax.Array:
    first = _apply_legal_step(board, action)

    def body(carry):
        i, state = carry
        move = jnp.argmax(_scores(state))
        return i + 1, _apply_legal_step(state, move)

    # A long discard loop is valued at the current score at the horizon.
    _, end = jax.lax.while_loop(lambda c: (c[0] < 62) & ~c[1].done, body, (0, first))
    points = board_score(end)
    return points[board.to_move] - points[1 - board.to_move]


def expert_v5_action(state: State) -> jax.Array:
    """Compare four placements on the same 256 hypothetical deals."""
    scores = _scores(state)
    hand = current_hand_sorted(state).astype(jnp.int32)
    slots = jnp.arange(8)
    # Wagers of the same color are interchangeable. Keep one representative.
    duplicate = (hand % 12 < 3) & (slots > 0) & (hand // 12 == hand[slots - 1] // 12)
    options = jnp.where(duplicate[:, None, None], -1e6, scores.reshape(8, 2, 6)).reshape(16, 6)
    values, placements = jax.lax.top_k(options.max(-1), 4)
    moves = placements * 6 + options.argmax(-1)[placements]
    moves = jnp.where(values < -500, moves[0], moves)
    # Derive randomness from visible information only, independent of the
    # opponent sampling key, match seed and actual deck order.
    seed = state.step_count * 64007 + (hand * jnp.arange(1, 9) ** 3).sum() + 123
    keys = jax.random.split(jax.random.PRNGKey(seed), 256)
    boards = jax.vmap(_sample_board, (None, 0))(state, keys)
    outcomes = jax.vmap(lambda a: jax.vmap(_simulate, (0, None))(boards, a))(moves)
    prior = jnp.maximum(values - values[0], -45.0)
    return moves[jnp.argmax(outcomes.mean(1) + 0.21 * prior)].astype(jnp.int32)
