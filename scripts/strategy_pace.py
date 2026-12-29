"""Check for long discard loops on held-out self-play deals after training."""

import argparse
import csv
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.native import load_native
from scripts.strategy_data import LAMBDAS, UPDATES


@jax.jit
def run(net, env, key):
    def step(carry):
        t, env, stats, valid = carry
        mover = env.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, mover)
        logits = op.policy_logits(net, obs, mask, state=env, who=mover)
        action = jax.random.categorical(jax.random.fold_in(key, t), logits)
        live = ~env.done
        legal = mask[jnp.arange(len(action)), action]
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, action)
        end = board.done & live
        delta = jnp.stack([
            end, live, live & (action % 6 == 0), end & (board.draw_ptr < 60),
            end & (board.step_count == 400), end & (board.draw_ptr == 60),
        ], axis=1)
        return t + 1, after, stats + delta.astype(jnp.int32), valid & (legal | ~live).all()

    _, final, stats, valid = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step, (0, env, jnp.zeros((len(env.done), 6), jnp.int32), jnp.array(True)),
    )
    return stats, valid & final.done.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/pured"))
    parser.add_argument("--out", type=Path, default=Path("runs/tmp/strategy-d/pace"))
    parser.add_argument("--lambdas", nargs="+", type=int, default=LAMBDAS)
    parser.add_argument("--updates", nargs="+", type=int, default=UPDATES)
    parser.add_argument("--games", type=int, default=128)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_default_matmul_precision", "highest")
    env = jax.vmap(op.match_reset_from)(*op.match_bank(2026123003, args.games))
    for lam, update in itertools.product(args.lambdas, args.updates):
        name = "state.bin" if update == 1000 else f"state.bin.update{update}"
        net, step = load_native(args.root / f"d{lam}" / name)
        if not isinstance(net, MinimalActor) or step != 128 * update:
            raise ValueError("Unexpected policy or update count")
        stats, valid = jax.device_get(run(net, env, jax.random.PRNGKey(2026123004)))
        rounds, turns, stock, forced, cap, exhausted = stats.sum(0)
        if not valid or np.any(stats[:, 0] != 3) or rounds != forced + exhausted:
            raise ValueError("Incomplete self-play")
        if not 44 * exhausted <= stock <= 44 * rounds or not forced <= cap <= rounds:
            raise ValueError("Invalid deck counts")
        row = {
            "lambda": lam / 100, "update": update, "matches": args.games, "rounds": rounds,
            "turns": turns, "draws_from_stock": stock, "stock_fraction": stock / turns,
            "turns_per_round": turns / rounds, "capped": cap, "capped_nonempty": forced,
        }
        with (args.out / f"d{lam}-{update}.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
            writer.writeheader()
            writer.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()
