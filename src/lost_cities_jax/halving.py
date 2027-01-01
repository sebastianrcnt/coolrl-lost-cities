"""Flat Sequential Halving after Pepels et al. 2016. See docs/plans/sequential-halving.md."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import (
    _apply_legal_step,
    board_score,
    current_hand_sorted,
    legal_action_mask,
)
from lost_cities_jax.expert_v5 import _scores
from lost_cities_jax.ismcts import redeal
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    HAND_SIZE,
    LOC_P0_BOARD,
    LOC_P0_HAND,
    MAX_STEPS,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
    PLAY,
)

RULES = ("loose", "strict", "uniform", "expert")
CHUNK = 131_072
_RANKS = np.maximum(np.arange(CARDS_PER_COLOR) - 1, 0) * (np.arange(CARDS_PER_COLOR) >= 3)


def promising(board, rule):
    """(5, 12) cards with which the mover may open their color."""
    me = board.to_move.astype(jnp.int32)
    loc = board.card_loc.reshape(N_COLORS, CARDS_PER_COLOR)
    stock = N_CARDS - board.draw_ptr
    mine = loc == LOC_P0_HAND + me
    unseen = (loc == 0) | ((loc == LOC_P0_HAND + 1 - me) & ~board.hand_public.reshape(loc.shape))
    above = _RANKS[None] >= _RANKS[:, None]  # [opening card, later card], wagers score 0

    # The highest cards that fit in the remaining turns if both players draw from the stock.
    numbers = (loc < LOC_P0_BOARD) | (loc > LOC_P0_BOARD + 1)
    numbers &= _RANKS > 0
    higher = jnp.cumsum(numbers[:, ::-1], 1)[:, ::-1]
    best = jnp.where(numbers & (higher <= (stock + 1) // 2), _RANKS, 0)
    chance = (best[:, None] * above).sum(-1) > 20
    if rule == "loose":
        return chance
    # mine + stock / 2 / hidden * unseen > 20 in integers. Floats misjudge an exact 20.
    hidden = jnp.maximum(unseen.sum(), 1)
    expected = ((2 * hidden * mine + stock * unseen) * _RANKS)[:, None] * above
    return chance & (expected.sum(-1) > 40 * hidden)


def placements(board, rule):
    """(8, 2) plays and discards the rule allows."""
    me = board.to_move.astype(jnp.int32)
    hand = current_hand_sorted(board)
    color, slot = divmod(hand, CARDS_PER_COLOR)
    rank = jnp.asarray(_RANKS)[slot]
    opened = board.col_len > 0
    can_play = legal_action_mask(board).reshape(HAND_SIZE, N_PLACE_TYPES, -1)[:, PLAY, 0]
    lower = (color == color[:, None]) & (rank > 0) & (rank < rank[:, None]) & can_play
    fine_open = promising(board, rule)[color, slot]
    play = can_play & jnp.where(opened[me, color], ~lower.any(1), fine_open)
    # A wager fits an open color only before its first number.
    fits_rival = opened[1 - me, color] & jnp.where(
        slot < 3, board.col_top[1 - me, color] == 0, rank > board.col_top[1 - me, color]
    )
    discard = ~(can_play & opened[me, color]) & ~fits_rival
    options = jnp.stack([play, discard], 1)
    return jnp.where(options.any(), options, jnp.arange(N_PLACE_TYPES) == DISCARD)


def draw_source(board, place):
    """The best pile card for an own open color after this placement, or the stock."""
    me = board.to_move.astype(jnp.int32)
    card, kind = divmod(place, N_PLACE_TYPES)
    color, slot = divmod(current_hand_sorted(board)[card], CARDS_PER_COLOR)
    legal = legal_action_mask(board).reshape(HAND_SIZE, N_PLACE_TYPES, N_DRAW_SOURCES)
    top_card = board.pile[jnp.arange(N_COLORS), jnp.maximum(board.pile_len - 1, 0)] % 12
    top_rank = jnp.asarray(_RANKS)[top_card]
    placed = (kind == PLAY) & (jnp.arange(N_COLORS) == color)
    top = board.col_top[me]
    reached = jnp.where(placed, jnp.maximum(jnp.asarray(_RANKS)[slot], top), top)
    fits = jnp.where(top_card < 3, reached == 0, top_rank > reached)
    useful = legal[card, kind, 1:] & ((board.col_len[me] > 0) | placed) & fits
    return jnp.where(useful.any(), 1 + jnp.argmax(useful * (1 + top_rank)), 0)


def playout_action(board, key, rule):
    """A random move without the obvious mistakes.

    ``uniform`` keeps every legal move and ``expert`` is the greedy rule of Expert V5.
    """
    if rule == "expert":
        return jnp.argmax(_scores(board))
    if rule == "uniform":
        noise = jax.random.gumbel(key, (N_ACTIONS,))
        return jnp.argmax(jnp.where(legal_action_mask(board), noise, -jnp.inf))
    options = placements(board, rule).ravel()
    place = jnp.argmax(jnp.where(options, jax.random.gumbel(key, options.shape), -jnp.inf))
    return place * N_DRAW_SOURCES + draw_source(board, place)


def playout(board, action, key, rule):
    """Redeal what the mover cannot see, play the move and finish the round."""
    deal, moves = jax.random.split(key)
    seat = board.to_move.astype(jnp.int32)
    first = _apply_legal_step(redeal(board, deal), action)

    def body(state):
        move = playout_action(state, jax.random.fold_in(moves, state.step_count), rule)
        return _apply_legal_step(state, move)

    last = first.step_count + 62 if rule == "expert" else MAX_STEPS
    points = board_score(jax.lax.while_loop(lambda s: ~s.done & (s.step_count < last), body, first))
    return points[seat] - points[1 - seat]


@partial(jax.jit, static_argnames=("rule",))
def _run(boards, ids, actions, used, key, rule):
    keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(len(ids)))
    picked = jax.tree.map(lambda x: x[ids], boards)
    margin = jax.vmap(partial(playout, rule=rule))(picked, actions, keys)
    return jax.ops.segment_sum(
        jnp.where(used, margin, 0), ids * N_ACTIONS + actions, boards.done.shape[0] * N_ACTIONS
    )


@jax.jit
def candidates(boards):
    """Legal moves with one representative per set of interchangeable wagers."""

    def one(board):
        hand = current_hand_sorted(board)
        color, slot = divmod(hand, CARDS_PER_COLOR)
        same = jnp.r_[False, (color[1:] == color[:-1]) & (slot[1:] < 3)]
        return legal_action_mask(board) & ~jnp.repeat(same, N_PLACE_TYPES * N_DRAW_SOURCES)

    return jax.vmap(one)(boards)


def _jax_sums(boards, ids, actions, each, key, rule, chunk):
    """Margins summed per (board, action). Every candidate gets ``each`` playouts."""
    totals = np.zeros((len(boards.done), N_ACTIONS))
    # Interleave a board's candidates so that they share each batch.
    first = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    size = np.diff(np.r_[first, len(ids)])
    jobs = each[first] * size
    row = np.repeat(np.arange(len(first)), jobs)
    turn = np.arange(len(row)) - np.repeat(np.cumsum(jobs) - jobs, jobs)
    pick = first[row] + turn % size[row]
    ids, actions = ids[pick], actions[pick]
    for part, lo in enumerate(range(0, len(ids), chunk)):
        n = min(chunk, len(ids) - lo)
        pad = (0, chunk - n)
        got = _run(
            boards,
            np.pad(ids[lo : lo + n], pad),
            np.pad(actions[lo : lo + n], pad),
            np.arange(chunk) < n,
            jax.random.fold_in(key, part),
            rule,
        )
        totals += np.asarray(got, float).reshape(totals.shape)
    return totals


def choose(boards, active, key, rule, budget, chunk=CHUNK, kernel=None, allowed=None):
    """Sequential Halving for every active board. Returns moves and the playouts used.

    ``kernel`` is a ``halving_native.Kernel`` that replaces the JAX playouts. ``allowed``
    restricts the candidates to a (board, action) mask.
    """
    if kernel is not None and rule not in ("strict", "expert"):
        raise ValueError("The native kernel only implements strict and expert playouts")
    legal = np.asarray(candidates(boards)) & np.asarray(active)[:, None]
    if allowed is not None:
        legal &= allowed
    size = legal.sum(1)
    order = np.argsort(~legal, axis=1, kind="stable")  # survivors first
    stages = np.ceil(np.log2(np.maximum(size, 1))).astype(int)
    totals, visits = np.zeros(legal.shape), np.zeros(legal.shape, int)
    packed = kernel.pack(boards) if kernel is not None else None
    spent = 0
    for stage in range(stages.max(initial=0)):
        live = np.flatnonzero(size > 1)
        ids = np.repeat(live, size[live])
        actions = order[live][np.arange(N_ACTIONS) < size[live][:, None]]
        each = budget // (size[ids] * stages[ids])
        if not each.all():
            raise ValueError("The budget must cover every candidate once per stage")
        stage_key = jax.random.fold_in(key, stage)
        if kernel is not None:
            totals[ids, actions] += kernel.sums(packed, ids, actions, each, stage_key, rule)
        else:
            totals += _jax_sums(boards, ids, actions, each, stage_key, rule, chunk)
        visits[ids, actions] += each
        spent += int(each.sum())
        mean = totals / np.maximum(visits, 1)
        alive = np.arange(N_ACTIONS) < size[:, None]
        rank = np.where(alive, -np.take_along_axis(mean, order, 1), np.inf)
        ranked = np.take_along_axis(order, np.argsort(rank, axis=1, kind="stable"), 1)
        order[live] = ranked[live]
        size[live] = (size[live] + 1) // 2
    return order[:, 0], spent
