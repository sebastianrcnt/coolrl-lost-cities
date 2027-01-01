"""Paired three-round matches between Sequential Halving and another player.

Each player is a playout rule (loose, strict, uniform), v4, v5, a native PPO state file or
``run:update`` for a JAX training run.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from eval_actors import load

from lost_cities_jax import opponents as op
from lost_cities_jax.halving import RULES, choose
from lost_cities_jax.halving_native import Kernel
from lost_cities_jax.match import N_ROUNDS


@jax.jit
def policy_moves(net, env, key):
    who = env.round.to_move.astype(jnp.int32)
    mask = jax.vmap(op.match_legal_action_mask)(env)
    obs = jax.vmap(op.match_observation)(env, who)
    return jax.random.categorical(key, op.policy_logits(net, obs, mask, state=env, who=who))


@partial(jax.jit, static_argnames="bot")
def expert_moves(bot, env, turn):
    if bot == "v5":
        return op.search_actions(env.round, turn)
    return jax.vmap(op.expert_v4_action)(env.round)


def load_player(name):
    if name in RULES or name in ("v4", "v5"):
        return name
    path, _, update = name.partition(":")
    return load(Path(path), int(update or 0))


@jax.jit
def advance(env, moves):
    live = ~env.done
    legal = jax.vmap(op.match_legal_action_mask)(env)[jnp.arange(len(moves)), moves]
    after, _, _, board = jax.vmap(op.match_step_with_round)(env, moves)
    ended = live & board.done
    opened = (board.col_len > 0).sum(-1) * ended[:, None]
    forced = ended & (board.draw_ptr < op.N_CARDS)
    return after, opened, ended, forced, (legal | ~live).all()


def play(players, env, seats, seed, budget, kernel=None):
    """players[0] sits at ``seats``."""
    opened, rounds = np.zeros((len(seats), 2), int), np.zeros(len(seats), int)
    history, spent, searched, forced = [], [0, 0], [0, 0], 0
    for ply in range(op.MATCH_SCAN_STEPS):
        live = ~np.asarray(env.done)
        if not live.any():
            break
        first = np.asarray(env.round.to_move) == seats
        moves = np.zeros(len(seats), int)
        for i, player in enumerate(players):
            turn = live & (first == (i == 0))
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), i), ply)
            if isinstance(player, str) and player in ("v4", "v5"):
                got = np.asarray(expert_moves(player, env, jnp.asarray(turn)))
            elif isinstance(player, str):
                got, used = choose(env.round, turn, key, player, budget, kernel=kernel)
                spent[i] += used
                searched[i] += int(turn.sum())
            else:
                got = np.asarray(policy_moves(player, env, key))
            moves = np.where(turn, got, moves)
        env, new, ended, cut, ok = advance(env, jnp.asarray(moves))
        if not ok:
            raise RuntimeError(f"Illegal move at ply {ply}")
        history.append(np.where(live, moves, -1).astype(np.int8))
        opened += np.asarray(new)
        rounds += np.asarray(ended)
        forced += int(cut.sum())
        if ply % 20 == 0:
            print(f"ply {ply} live {live.sum()} playouts {sum(spent):,}", flush=True)
    if not np.asarray(env.done).all() or (rounds != N_ROUNDS).any():
        raise RuntimeError("Incomplete evaluation")
    idx = np.arange(len(seats))
    score = np.asarray(jax.vmap(op.match_score)(env))
    points = np.stack([score[idx, seats], score[idx, 1 - seats]], 1)
    opens = np.stack([opened[idx, seats], opened[idx, 1 - seats]], 1)
    return points, opens, np.stack(history), spent, searched, forced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("players", nargs=2)
    parser.add_argument("--deals", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026122701)
    parser.add_argument("--move-seed", type=int, default=2026122702)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--kernel", type=Path, help="Library built by rocm/halving.sh")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    players = [load_player(p) for p in args.players]
    env, seats = op.paired_bank(args.seed, args.deals)
    kernel = Kernel(args.kernel) if args.kernel else None
    start = time.perf_counter()
    points, opens, moves, spent, searched, forced = play(
        players, env, np.asarray(seats), args.move_seed, args.budget, kernel
    )
    lead = points[:, 0] - points[:, 1]
    row = dict(
        players=args.players,
        matches=len(lead),
        budget=args.budget,
        seed=args.seed,
        kernel=bool(kernel),
        wins=int((lead > 0).sum()),
        draws=int((lead == 0).sum()),
        losses=int((lead < 0).sum()),
        win=op.paired_estimate(lead > 0),
        margin=op.paired_estimate(lead),
        points=points.mean(0).tolist(),
        opened_per_round=(opens.mean(0) / N_ROUNDS).tolist(),
        plies=float((moves >= 0).sum(0).mean()),
        forced_rounds=forced,
        searched_moves=searched,
        playouts=spent,
        seconds=time.perf_counter() - start,
    )
    np.savez_compressed(args.output, points=points, opens=opens, moves=moves, seats=seats)
    args.output.with_suffix(".json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
