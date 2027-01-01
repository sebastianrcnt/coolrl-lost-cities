"""Paired three-round matches between Sequential Halving and another player.

Each player is a playout rule (loose, strict, uniform) or a native PPO state file.
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.halving import RULES, choose
from lost_cities_jax.match import N_ROUNDS
from lost_cities_jax.native import load_native


@jax.jit
def policy_moves(net, env, key):
    who = env.round.to_move.astype(jnp.int32)
    mask = jax.vmap(op.match_legal_action_mask)(env)
    obs = jax.vmap(op.match_observation)(env, who)
    return jax.random.categorical(key, op.policy_logits(net, obs, mask, state=env, who=who))


@jax.jit
def advance(env, moves):
    live = ~env.done
    legal = jax.vmap(op.match_legal_action_mask)(env)[jnp.arange(len(moves)), moves]
    after, _, _, board = jax.vmap(op.match_step_with_round)(env, moves)
    ended = live & board.done
    opened = (board.col_len > 0).sum(-1) * ended[:, None]
    return after, opened, ended, (legal | ~live).all()


def play(players, env, seats, seed, budget):
    """players[0] sits at ``seats``."""
    opened, rounds = np.zeros((len(seats), 2), int), np.zeros(len(seats), int)
    history, spent, searched = [], [0, 0], [0, 0]
    for ply in range(op.MATCH_SCAN_STEPS):
        live = ~np.asarray(env.done)
        if not live.any():
            break
        first = np.asarray(env.round.to_move) == seats
        moves = np.zeros(len(seats), int)
        for i, player in enumerate(players):
            turn = live & (first == (i == 0))
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), i), ply)
            if isinstance(player, str):
                got, used = choose(env.round, turn, key, player, budget)
                spent[i] += used
                searched[i] += int(turn.sum())
            else:
                got = np.asarray(policy_moves(player, env, key))
            moves = np.where(turn, got, moves)
        env, new, ended, ok = advance(env, jnp.asarray(moves))
        if not ok:
            raise RuntimeError(f"Illegal move at ply {ply}")
        history.append(np.where(live, moves, -1).astype(np.int8))
        opened += np.asarray(new)
        rounds += np.asarray(ended)
        if ply % 20 == 0:
            print(f"ply {ply} live {live.sum()} playouts {sum(spent):,}", flush=True)
    if not np.asarray(env.done).all() or (rounds != N_ROUNDS).any():
        raise RuntimeError("Incomplete evaluation")
    idx = np.arange(len(seats))
    score = np.asarray(jax.vmap(op.match_score)(env))
    points = np.stack([score[idx, seats], score[idx, 1 - seats]], 1)
    opens = np.stack([opened[idx, seats], opened[idx, 1 - seats]], 1)
    return points, opens, np.stack(history), spent, searched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("players", nargs=2)
    parser.add_argument("--deals", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2026122701)
    parser.add_argument("--move-seed", type=int, default=2026122702)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    players = [p if p in RULES else load_native(Path(p))[0] for p in args.players]
    env, seats = op.paired_bank(args.seed, args.deals)
    start = time.perf_counter()
    points, opens, moves, spent, searched = play(
        players, env, np.asarray(seats), args.move_seed, args.budget
    )
    lead = points[:, 0] - points[:, 1]
    row = dict(
        players=args.players,
        matches=len(lead),
        budget=args.budget,
        seed=args.seed,
        wins=int((lead > 0).sum()),
        draws=int((lead == 0).sum()),
        losses=int((lead < 0).sum()),
        win=op.paired_estimate(lead > 0),
        margin=op.paired_estimate(lead),
        points=points.mean(0).tolist(),
        opened_per_round=(opens.mean(0) / N_ROUNDS).tolist(),
        searched_moves=searched,
        playouts=spent,
        seconds=time.perf_counter() - start,
    )
    np.savez_compressed(args.output, points=points, opens=opens, moves=moves, seats=seats)
    args.output.with_suffix(".json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
