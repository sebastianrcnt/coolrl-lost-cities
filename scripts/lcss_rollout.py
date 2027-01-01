"""Playouts on the CPU for LCSS v2. See docs/plans/lcss-v2.md."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import _apply_legal_step, board_score, legal_action_mask
from lost_cities_jax.expert import expert_v4_action
from lost_cities_jax.expert_v5 import _scores
from lost_cities_jax.match import MatchState, match_legal_action_mask
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.types import State

BATCH = 8192
HORIZON = 90  # Plies after the first move. A longer pile loop is valued at its current score.


def as_match(s):
    """The third round after two scoreless ones."""
    n = len(s.done)
    orders = jnp.broadcast_to(jnp.arange(60, dtype=jnp.int8), (n, 3, 60))
    zero = jnp.zeros((n, 3), jnp.int8)
    return MatchState(s, orders, zero, jnp.full(n, 2), jnp.zeros((n, 2), jnp.int32), s.done)


def net_logits(actor, s):
    from lost_cities_jax.opponents import policy_logits

    m, who = as_match(s), s.to_move.astype(jnp.int32)
    x = jax.vmap(match_observation)(m, who)
    return policy_logits(actor, x, jax.vmap(match_legal_action_mask)(m), state=m, who=who)


def v5_rule(s):
    """The placement rule of Expert V5 without its search."""
    return jnp.argmax(jax.vmap(_scores)(s), -1)


def v4_rule(s):
    return jax.vmap(expert_v4_action)(s)


def pure_rule(path=Path("runs/tmp/pure3000/state.bin")):
    from lost_cities_jax.native import load_native

    actor = load_native(path)[0]
    return lambda s: jnp.argmax(net_logits(actor, s), -1)


def deal(s, key):
    """All unseen cards are equally likely in the rival's hand and at every deck position."""
    unseen = s.card_loc == 0
    order = jnp.argsort(jnp.where(unseen, jax.random.uniform(key, (60,)), 2.0))
    n = unseen.sum()
    # order[:8] go to the rival, order[8:n] fill the deck from draw_ptr on.
    place = jnp.argsort(order)
    loc = jnp.where(unseen & (place < 8), 2, s.card_loc).astype(jnp.int8)
    deck = order[(jnp.arange(60) - s.draw_ptr + 8) % 60].astype(jnp.int8)
    return s._replace(card_loc=loc, deck_order=deck), n


@partial(jax.jit, static_argnums=0)
def _run(policy, states, actions, keys):
    s = jax.vmap(lambda x, k: deal(x, k)[0])(states, keys)
    s = jax.vmap(_apply_legal_step)(s, actions)

    def body(c):
        i, s = c
        t = jax.vmap(_apply_legal_step)(s, policy(s))
        keep = s.done
        t = jax.tree.map(
            lambda new, old: jnp.where(keep.reshape((-1,) + (1,) * (new.ndim - 1)), old, new), t, s
        )
        return i + 1, t

    _, s = jax.lax.while_loop(lambda c: (c[0] < HORIZON) & ~c[1].done.all(), body, (0, s))
    b = jax.vmap(board_score)(s)
    return b[:, 0] - b[:, 1]


def playouts(policy, states, row, action, deals, seed):
    """Final round margin of the mover, [task, deal]. Options of a row share their deals."""
    row, action = np.asarray(row), np.asarray(action)
    r = np.repeat(row, deals)
    a = np.repeat(action, deals)
    d = np.tile(np.arange(deals), len(row))
    base = jax.random.PRNGKey(seed)
    fold = jax.jit(jax.vmap(lambda i, j: jax.random.fold_in(jax.random.fold_in(base, i), j)))
    out = np.empty(len(r), np.float32)
    # Rows with a similar deck end together, which keeps the lockstep loop short.
    order = np.argsort(states.draw_ptr[r], kind="stable")
    for i in range(0, len(r), BATCH):
        at = order[i : i + BATCH]
        full = np.resize(at, BATCH)
        x = jax.tree.map(lambda v: jnp.asarray(v[r[full]]), states)
        got = _run(policy, x, jnp.asarray(a[full], jnp.int32), fold(r[full], d[full]))
        out[at] = np.asarray(got)[: len(at)]
    return out.reshape(len(row), deals)


def legal(states):
    return np.asarray(jax.jit(jax.vmap(legal_action_mask))(jax.tree.map(jnp.asarray, states)))


__all__ = [
    "State",
    "as_match",
    "legal",
    "net_logits",
    "playouts",
    "pure_rule",
    "v4_rule",
    "v5_rule",
]
