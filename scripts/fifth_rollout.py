"""Fork native MLP games at a proposed fifth expedition and save CUDA replay inputs."""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native

N = 4096
CANDIDATES = 4608
LIMIT = op.MATCH_SCAN_STEPS


def decide(net, s, seats, key, expert, ban=None):
    who = s.round.to_move.astype(jnp.int32)
    mask = jax.vmap(op.match_legal_action_mask)(s)
    if ban is not None:
        limited = jax.vmap(op.restrict_openings, (0, 0, None))(s.round, mask, 4)
        mask = jnp.where((ban & (who == seats))[:, None], limited, mask)
    logits = op.policy_logits(net, jax.vmap(op.match_observation)(s, who), mask)
    # Same Gumbel noise for corresponding actions in A, B and C.
    size = len(seats) if ban is None else len(seats) // 3
    noise = jax.random.gumbel(key, (size, logits.shape[1]))
    action = (logits.reshape(-1, size, logits.shape[1]) + noise).argmax(2).reshape(-1)
    if expert:
        rival = op.opponent_actions(s.round, mask, op.BOTS.index("expert4"))
        action = jnp.where(who == seats, action, rival)
    return action.astype(jnp.int32)


@jax.jit(static_argnames=("expert", "first_chance"))
def collect(net, initial, seats, target, key, expert, first_chance=False):
    """Stop at the sampled opening or the first legal opportunity in the assigned round."""
    idx = jnp.arange(len(seats))

    def step(c):
        t, s, proposal, when, trace = c
        action = decide(net, s, seats, jax.random.fold_in(key, t), expert)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, action)
        active = (proposal < 0) & ~s.done & (s.round_idx <= target)
        trigger = (board.col_len[idx, seats] > 0).sum(1) == 5
        if first_chance:
            hand = jax.vmap(op.current_hand_sorted)(s.round)
            trigger = (s.round.col_len[idx[:, None], seats[:, None], hand // 12] == 0).any(1)
        hit = (
            active
            & (s.round_idx == target)
            & (s.round.to_move == seats)
            & ((s.round.col_len[idx, seats] > 0).sum(1) == 4)
            & trigger
        )
        advance = active & ~hit
        state = jax.tree.map(
            lambda x, y: jnp.where(advance.reshape((-1,) + (1,) * (x.ndim - 1)), x, y),
            after,
            s,
        )
        return (
            t + 1,
            state,
            jnp.where(hit, action, proposal),
            jnp.where(hit, t, when),
            trace.at[t].set(action.astype(jnp.uint8)),
        )

    def more(c):
        t, s, a, _, _ = c
        return (t < LIMIT) & ((a < 0) & ~s.done & (s.round_idx <= target)).any()

    missing = jnp.full(seats.shape, -1, jnp.int32)
    return jax.lax.while_loop(
        more, step, (0, initial, missing, missing, jnp.zeros((LIMIT, len(seats)), jnp.uint8))
    )


@jax.jit(static_argnames=("expert",))
def rollout(net, initial, seats, proposed, key, expert, deferred=None):
    idx = jnp.arange(3 * N)
    arm = idx // N
    target = jnp.tile(initial.round_idx, 3)
    seats = jnp.tile(seats, 3)
    env = jax.tree.map(lambda x: jnp.concatenate([x] * 3), initial)

    def step(c):
        t, s, stats, trace = c
        ban = (arm > 0) & ((t == 0) | ((arm == 2) & (s.round_idx == target)))
        act = decide(net, s, seats, jax.random.fold_in(key, t), expert, ban)
        act = jnp.where((t == 0) & (arm == 0), jnp.tile(proposed, 3), act)
        if deferred is not None:
            act = jnp.where((t == 0) & (arm != 0), jnp.tile(deferred, 3), act)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, act)
        end = ~s.done & board.done & (s.round_idx == target)
        scores = jax.vmap(op.expedition_scores)(board)
        row = jnp.stack(
            [
                scores[idx, seats].sum(1),
                scores[idx, 1 - seats].sum(1),
                (board.col_len[idx, seats] > 0).sum(1),
                board.step_count,
            ],
            1,
        )
        return (
            t + 1,
            after,
            jnp.where(end[:, None], row, stats),
            trace.at[t].set(act.astype(jnp.uint8)),
        )

    t, final, stats, trace = jax.lax.while_loop(
        lambda c: (c[0] < LIMIT) & ~c[1].done.all(),
        step,
        (0, env, jnp.zeros((3 * N, 4), jnp.int32), jnp.zeros((LIMIT, 3 * N), jnp.uint8)),
    )
    pts = jax.vmap(op.match_score)(final)
    margin = pts[idx, seats] - pts[idx, 1 - seats]
    return t, final.done.all(), jnp.column_stack([stats, margin]).reshape(3, N, 5), trace


def choices(net, compare, s, seats, out):
    """Pair actions conditional on opening or waiting, independent of the binary draw."""
    mask = jax.vmap(op.match_legal_action_mask)(s)
    wait = jax.vmap(op.restrict_openings, (0, 0, None))(s.round, mask, 4)
    opening = mask & ~wait
    assert opening.any(1).all() and wait.any(1).all()
    obs = jax.vmap(op.match_observation)(s, seats)
    logits = op.policy_logits(net, obs, mask)
    other = op.policy_logits(compare, obs, mask)

    def prob(x):
        return (jax.nn.softmax(x, axis=1) * opening).sum(1)

    p, q = prob(logits), prob(other)
    u = jax.random.uniform(jax.random.PRNGKey(890001), (len(seats),))
    yes = jax.random.categorical(jax.random.PRNGKey(890002), jnp.where(opening, logits, -jnp.inf))
    no = jax.random.categorical(jax.random.PRNGKey(890003), jnp.where(wait, logits, -jnp.inf))
    assert opening[jnp.arange(N), yes].all() and wait[jnp.arange(N), no].all()
    np.savez(out / "choices.npz", p=p, q=q, u=u, yes=yes, no=no)
    print(
        "Open probabilities",
        float(p.mean()),
        float(q.mean()),
        "sampled",
        int((u < p).sum()),
        flush=True,
    )
    return yes, no


def run(net, out, expert, *, compare=None, continuation=None, candidates=CANDIDATES):
    start = time.monotonic()
    deals, coins = op.match_bank(2026122718, candidates)
    env = jax.vmap(op.match_reset_from)(deals, coins)
    seats = jnp.arange(candidates) % 2
    target = jnp.arange(candidates) % 3
    key = jax.random.PRNGKey(2026122719)
    _, s, a, when, trace = collect(net, env, seats, target, key, expert, compare is not None)
    ids = np.flatnonzero(np.asarray(a) >= 0)
    print("Found", len(ids), "of", candidates, flush=True)
    assert len(ids) >= N
    ids = np.random.default_rng(2026122720).choice(ids, N, replace=False)
    s = jax.tree.map(lambda x: x[ids], s)
    seats, a, when = seats[ids], a[ids], when[ids]
    deferred = None
    if compare is not None:
        a, deferred = choices(net, compare, s, seats, out)
    if continuation is not None:
        net = continuation
    hand = jax.vmap(op.current_hand_sorted)(s.round)
    card = hand[jnp.arange(N), a // 12]
    left = 60 - s.round.draw_ptr
    assert (s.round.to_move == seats).all() and (
        (s.round.col_len[jnp.arange(N), seats] > 0).sum(1) == 4
    ).all()
    assert (s.round_idx == target[ids]).all() and (a % 12 < 6).all()
    assert (s.round.col_len[jnp.arange(N), seats, card // 12] == 0).all()
    assert (jax.vmap(op.match_legal_action_mask)(s)[jnp.arange(N), a]).all()
    np.savez(
        out / "meta.npz",
        ids=ids,
        seat=seats,
        rd=s.round_idx,
        left=left,
        card=card,
        act=a,
        when=when,
    )
    meta = np.column_stack(
        [s.deck_orders.reshape(N, -1), s.coin_flips, seats, s.round_idx, left, a, when]
    )
    meta.astype("<i4").tofile(out / "meta.bin")
    np.asarray(trace[:, ids]).T.tofile(out / "prefix.bin")
    results = []
    for i in range(64):
        t, done, stats, actions = jax.device_get(
            rollout(net, s, seats, a, jax.random.PRNGKey(505000 + i), expert, deferred)
        )
        assert done and (stats[:, :, 3] > 0).all()
        assert (stats[0, :, 2] == 5).all() and (stats[2, :, 2] == 4).all()
        assert (actions[0, :N] == a).all() and (actions[0, N : 2 * N] == actions[0, 2 * N :]).all()
        assert (actions[0, N : 2 * N] != a).all()
        with (out / f"trace{i}.bin").open("wb") as file:
            np.array([t], dtype="<i4").tofile(file)
            stats.astype("<i4").tofile(file)
            actions[:t].T.tofile(file)
        results.append(stats)
        if i == 0 or (i + 1) % 8 == 0:
            print(i + 1, round(time.monotonic() - start, 2), stats[:, :, 4].mean(1), flush=True)
    np.save(out / "scores.npy", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("rival", choices=["self", "expert4"])
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="Compare opening probabilities at first opportunity"
    )
    parser.add_argument(
        "--continue-with", type=Path, help="Use this policy after the initial action"
    )
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    net, steps = load_native(args.checkpoint)
    assert steps > 0 and jax.default_backend() == "gpu"
    compare = load_native(args.compare)[0] if args.compare else None
    continuation = load_native(args.continue_with)[0] if args.continue_with else None
    run(
        net,
        args.out,
        args.rival == "expert4",
        compare=compare,
        continuation=continuation,
        candidates=args.candidates,
    )
