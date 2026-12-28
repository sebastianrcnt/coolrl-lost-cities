"""Last-move scoring for the classic 20-point, three-round game.

No hidden hand or deck contents are used. The correction preserves the
decision to end. It does not force an early stop on a pile pickup.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from lost_cities_jax.action_review import play_deltas
from lost_cities_jax.engine import current_hand_sorted, legal_action_mask
from lost_cities_jax.match import N_ROUNDS, MatchState
from lost_cities_jax.types import CARDS_PER_COLOR, MAX_STEPS, N_CARDS, N_DRAW_SOURCES


class Finish(NamedTuple):
    action: jax.Array
    ends: jax.Array
    gain: jax.Array
    best: jax.Array
    delta: jax.Array
    opening: jax.Array


def finish(state: MatchState, proposal: jax.Array, mask: jax.Array | None = None) -> Finish:
    """Given a legal proposal in a live match, improve only its terminal move.

    'best' is the best deck-draw action. 'gain' is zero unless this proposal
    ends the entire match. Score deltas use the current player's perspective.
    """
    b = state.round
    if mask is None:
        mask = legal_action_mask(b)
    play, unopened = play_deltas(b, current_hand_sorted(b))
    stride = 2 * N_DRAW_SOURCES
    legal_play = mask[::stride]
    gains = jnp.where(legal_play, play, -100)
    best_gain = jnp.maximum(gains.max(), 0)
    best = jnp.where(best_gain > 0, stride * jnp.argmax(gains), N_DRAW_SOURCES)
    slot = proposal // stride
    placed = proposal % stride < N_DRAW_SOURCES
    delta = jnp.where(placed, play[slot], 0)
    last = (b.draw_ptr == N_CARDS - 1) & (proposal % N_DRAW_SOURCES == 0)
    ends = (
        ~state.done & (state.round_idx == N_ROUNDS - 1) & (last | (b.step_count == MAX_STEPS - 1))
    )
    return Finish(
        jnp.where(ends, best, proposal),
        ends,
        jnp.where(ends, best_gain - delta, 0),
        best,
        delta,
        placed & unopened[slot],
    )


class Review(NamedTuple):
    action: jax.Array
    signal: jax.Array
    opening: jax.Array
    gap: jax.Array
    stock: jax.Array


def review_endgame(
    state: MatchState, proposal: jax.Array, previous_signal=False, mask: jax.Array | None = None
) -> Review:
    """Final-round, two-card review for a legal proposal.

    Pass the previous turn's signal only if that player executed the proposal
    unchanged. It is public: a new expedition and its pile pickup are visible.
    Reset it at the start of each match. At one stock card this always ends.
    The guarantee compares *which seat* uses review, not each match vs raw.
    """
    b = state.round
    f = finish(state, proposal, mask)
    last_round = ~state.done & (state.round_idx == N_ROUNDS - 1)
    two = last_round & (b.draw_ptr == N_CARDS - 2)
    one = last_round & (b.draw_ptr == N_CARDS - 1)
    stock = proposal % N_DRAW_SOURCES == 0
    k = jnp.maximum(proposal % N_DRAW_SOURCES - 1, 0)
    idx = jnp.maximum(b.pile_len[k].astype(jnp.int32) - 1, 0)
    card = jnp.clip(b.pile[k, idx].astype(jnp.int32), 0, N_CARDS - 1)
    delta, _ = play_deltas(b, card)
    slot = card % CARDS_PER_COLOR
    top = b.col_top[b.to_move, k].astype(jnp.int32)
    playable = (top == 0) | (slot - 1 > top)
    signal = two & f.opening & ~stock & (~playable | (f.delta + delta < 0))
    choose_best = f.ends | one | (two & (stock | signal | previous_signal))
    best_delta = finish(state, f.best, mask).delta
    return Review(
        jnp.where(choose_best, f.best, proposal), signal, f.opening, best_delta - f.delta, stock
    )
