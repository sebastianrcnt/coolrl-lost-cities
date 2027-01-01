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
from lost_cities_jax.ismcts import redeal
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    HAND_SIZE,
    LOC_P0_BOARD,
    LOC_P0_HAND,
    N_ACTIONS,
    N_CARDS,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
    PLAY,
)

RULES = ("loose", "strict", "uniform")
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
    share = (stock / 2) / jnp.maximum(unseen.sum(), 1)
    expected = ((mine + share * unseen) * _RANKS)[:, None] * above
    return chance & (expected.sum(-1) > 20)


def playout_action(board, key, rule):
    """A random move without the obvious mistakes. ``uniform`` keeps every legal move."""
    legal = legal_action_mask(board)
    if rule == "uniform":
        return jnp.argmax(jnp.where(legal, jax.random.gumbel(key, (N_ACTIONS,)), -jnp.inf))
    legal = legal.reshape(HAND_SIZE, N_PLACE_TYPES, N_DRAW_SOURCES)
    me = board.to_move.astype(jnp.int32)
    hand = current_hand_sorted(board)
    color, slot = divmod(hand, CARDS_PER_COLOR)
    rank = jnp.asarray(_RANKS)[slot]
    opened = board.col_len > 0
    can_play = legal[:, PLAY, 0]
    lower = (color == color[:, None]) & (rank > 0) & (rank < rank[:, None]) & can_play
    fine_open = promising(board, rule)[color, slot]
    play = can_play & jnp.where(opened[me, color], ~lower.any(1), fine_open)
    # A wager fits an open color only before its first number.
    fits_rival = opened[1 - me, color] & jnp.where(
        slot < 3, board.col_top[1 - me, color] == 0, rank > board.col_top[1 - me, color]
    )
    discard = ~(can_play & opened[me, color]) & ~fits_rival
    options = jnp.stack([play, discard], 1)
    options = jnp.where(options.any(), options, jnp.arange(N_PLACE_TYPES) == DISCARD).ravel()
    place = jnp.argmax(jnp.where(options, jax.random.gumbel(key, options.shape), -jnp.inf))
    card, kind = divmod(place, N_PLACE_TYPES)

    # Take a pile card that fits an own open color after this placement.
    top_card = board.pile[jnp.arange(N_COLORS), jnp.maximum(board.pile_len - 1, 0)] % 12
    top_rank = jnp.asarray(_RANKS)[top_card]
    placed = (kind == PLAY) & (jnp.arange(N_COLORS) == color[card])
    reached = jnp.where(placed, jnp.maximum(rank[card], board.col_top[me]), board.col_top[me])
    fits = jnp.where(top_card < 3, reached == 0, top_rank > reached)
    useful = legal[card, kind, 1:] & (opened[me] | placed) & fits
    source = jnp.where(useful.any(), 1 + jnp.argmax(useful * (1 + top_rank)), 0)
    return place * N_DRAW_SOURCES + source


def playout(board, action, key, rule):
    """Redeal what the mover cannot see, play the move and finish the round."""
    deal, moves = jax.random.split(key)
    seat = board.to_move.astype(jnp.int32)
    first = _apply_legal_step(redeal(board, deal), action)

    def body(state):
        move = playout_action(state, jax.random.fold_in(moves, state.step_count), rule)
        return _apply_legal_step(state, move)

    points = board_score(jax.lax.while_loop(lambda s: ~s.done, body, first))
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


def choose(boards, active, key, rule, budget, chunk=CHUNK):
    """Sequential Halving for every active board. Returns moves and the playouts used."""
    legal = np.asarray(candidates(boards)) & np.asarray(active)[:, None]
    size = legal.sum(1)
    order = np.argsort(~legal, axis=1, kind="stable")  # survivors first
    stages = np.ceil(np.log2(np.maximum(size, 1))).astype(int)
    totals, visits = np.zeros(legal.shape), np.zeros(legal.shape, int)
    spent = 0
    for stage in range(stages.max(initial=0)):
        live = np.flatnonzero(size > 1)
        each = budget // (size[live] * stages[live])
        if not each.all():
            raise ValueError("The budget must cover every candidate once per stage")
        jobs = each * size[live]
        ids = np.repeat(live, jobs)
        turn = np.arange(len(ids)) - np.repeat(np.cumsum(jobs) - jobs, jobs)
        actions = order[ids, turn % size[ids]]
        stage_key = jax.random.fold_in(key, stage)
        for part, lo in enumerate(range(0, len(ids), chunk)):
            n = min(chunk, len(ids) - lo)
            pad = (0, chunk - n)
            got = _run(
                boards,
                np.pad(ids[lo : lo + n], pad),
                np.pad(actions[lo : lo + n], pad),
                np.arange(chunk) < n,
                jax.random.fold_in(stage_key, part),
                rule,
            )
            totals += np.asarray(got, float).reshape(totals.shape)
        alive = np.arange(N_ACTIONS) < size[:, None]
        grown = np.zeros_like(visits)
        grown[live] = each[:, None]
        np.put_along_axis(grown, order, np.take_along_axis(grown, order, 1) * alive, 1)
        visits += grown
        spent += len(ids)
        mean = totals / np.maximum(visits, 1)
        rank = np.where(alive, -np.take_along_axis(mean, order, 1), np.inf)
        ranked = np.take_along_axis(order, np.argsort(rank, axis=1, kind="stable"), 1)
        order[live] = ranked[live]
        size[live] = (size[live] + 1) // 2
    return order[:, 0], spent
