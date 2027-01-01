"""Single-observer ISMCTS for Pure MLP self-play, one tree per real decision."""

import jax
import jax.numpy as jnp

from lost_cities_jax.match import N_ROUNDS, match_legal_action_mask, match_score, match_step
from lost_cities_jax.match_obs import pure_observation
from lost_cities_jax.ppo import mask_logits
from lost_cities_jax.types import (
    CARD_CHANNELS,
    CARD_OBS_DIM,
    LOC_DECK,
    LOC_P0_HAND,
    N_ACTIONS,
    N_CARDS,
)


def redeal(board, key):
    """Uniformly redistribute unseen cards without consulting their actual order."""
    opponent = LOC_P0_HAND + 1 - board.to_move
    hidden = (board.card_loc == opponent) & ~board.hand_public
    pool = hidden | (board.card_loc == LOC_DECK)
    # Random ranks depend only on the public pool. Known cards and the sampled
    # hand fill the consumed prefix, leaving a shuffled stock at draw_ptr.
    rank = jax.random.permutation(key, N_CARDS)
    order = jnp.argsort(rank + pool * N_CARDS).astype(jnp.int8)
    in_stock = jnp.argsort(order) >= board.draw_ptr
    loc = jnp.where(pool, jnp.where(in_stock, LOC_DECK, opponent), board.card_loc)
    return board._replace(card_loc=loc.astype(board.card_loc.dtype), deck_order=order)


def determinize(env, key):
    """Redeal this round and sample the later ones."""
    hand_key, deals_key, coins_key = jax.random.split(key, 3)
    board = redeal(env.round, hand_key)
    deals = jax.vmap(lambda k: jax.random.permutation(k, N_CARDS))(
        jax.random.split(deals_key, N_ROUNDS)
    ).astype(jnp.int8)
    coins = jax.random.bernoulli(coins_key, shape=(N_ROUNDS,)).astype(jnp.int8)
    deals = deals.at[env.round_idx].set(board.deck_order)
    return env._replace(round=board, deck_orders=deals, coin_flips=coins)


def search(root, key, evaluate, config, scale, root_logits=None):
    """Return root visit counts. The sampled opponent plays its own masked policy.

    A node belongs to the observer. Its parent edge and resulting visible view
    distinguish chance outcomes. Stop at a round boundary and bootstrap from
    the freshly sampled deal. All values are future margins for the observer.
    """
    seat = root.round.to_move.astype(jnp.int32)
    size = config.simulations + 1
    ids = jnp.arange(size)

    def margin(env):
        scores = match_score(env)
        return (scores[seat] - scores[1 - seat]) / scale

    def select(logits, legal, visits, total):
        q = total / jnp.maximum(visits, 1)
        prior = jax.nn.softmax(mask_logits(logits, legal))
        bonus = config.c_puct * prior * jnp.sqrt(1 + visits.sum()) / (1 + visits)
        return jnp.argmax(mask_logits(q + bonus, legal)).astype(jnp.int32)

    # Within a parent edge, depth, carry and round are fixed. Only card
    # channels and the stock count can differ. No hash collisions.
    def signature(view, board):
        cards = view[:CARD_OBS_DIM].reshape(N_CARDS, CARD_CHANNELS).argmax(1)
        return jnp.append(cards, board.draw_ptr).astype(jnp.int8)

    if root_logits is None:
        obs = pure_observation(root, seat)
        root_logits, _ = evaluate(obs, obs)
    legal_root = match_legal_action_mask(root)
    # At most one expansion per simulation. Index zero is always the root.
    views = jnp.zeros((size, N_CARDS + 1), jnp.int8)
    parents = jnp.full(size, -1)
    counts = jnp.zeros((size, N_ACTIONS), jnp.int32)
    totals = jnp.zeros((size, N_ACTIONS))

    def simulate(i, tree):
        views, parents, counts, totals = tree
        deal, moves = jax.random.split(jax.random.fold_in(key, i))
        start = determinize(root, deal)
        first = select(root_logits, legal_root, counts[0], totals[0])
        child = match_step(start, first)[0]
        path = jnp.full(size, -1).at[0].set(first)
        baselines = jnp.zeros(size).at[0].set(margin(root))

        def descend(carry):
            env, depth, parent, path, baselines, _, _, _ = carry
            mover = env.round.to_move.astype(jnp.int32)
            mine = mover == seat
            view = pure_observation(env, seat)
            actor = pure_observation(env, mover)
            logits, value = evaluate(actor, view)
            legal = match_legal_action_mask(env)
            public = signature(view, env.round)
            same = (parents == parent) & (ids <= i) & jnp.all(views == public, axis=1)
            node = jnp.argmax(same)
            new = mine & ~same.any()
            stop = new | env.done | (depth == config.max_depth) | (env.round_idx != root.round_idx)
            best = select(logits, legal, counts[node], totals[node])
            reply = jax.random.categorical(
                jax.random.fold_in(moves, depth), mask_logits(logits, legal)
            )
            action = jnp.where(mine, best, reply).astype(jnp.int32)
            played = mine & ~stop
            path = path.at[node].set(jnp.where(played, action, path[node]))
            edge = jnp.where(played, node * N_ACTIONS + action, parent)
            score = margin(env)
            baselines = baselines.at[node].set(jnp.where(played, score, baselines[node]))
            leaf = score + jnp.where(env.done, 0.0, value)
            nxt = jax.lax.cond(stop, lambda: env, lambda: match_step(env, action)[0])
            return nxt, depth + 1, edge, path, baselines, stop, public, leaf

        init = (child, 1, first, path, baselines, False, views[0], 0.0)
        _, _, parent, path, baselines, _, view, result = jax.lax.while_loop(
            lambda c: ~c[5], descend, init
        )
        # Terminal and depth-limit leaves are never traversed further.
        taken = path[:, None] == jnp.arange(N_ACTIONS)
        return (
            views.at[i + 1].set(view),
            parents.at[i + 1].set(parent),
            counts + taken,
            totals + jnp.where(taken, (result - baselines)[:, None], 0.0),
        )

    tree = jax.lax.fori_loop(0, config.simulations, simulate, (views, parents, counts, totals))
    return tree[2][0]
