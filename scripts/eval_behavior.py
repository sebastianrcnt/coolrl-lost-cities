"""Evaluate frozen policies on the same complete matches with greedy or sampled play."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from lost_cities_jax.behavior import behavior_metrics, sample_round
from lost_cities_jax.match import match_legal_action_mask, match_reset_from, match_step_with_round
from lost_cities_jax.match_eval import MATCH_SCAN_STEPS, match_bank
from lost_cities_jax.match_obs import match_critic_observation, match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, mask_logits, restore_checkpoint
from lost_cities_jax.types import N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


@jax.jit
def evaluate(state, initial, sampling_key=None):
    def body(carry):
        t, env, totals = carry
        who = env.round.to_move.astype(jnp.int32)
        obs = jax.vmap(match_observation)(env, who)
        critic = jax.vmap(match_critic_observation)(env, who)
        logits, _ = state.apply_fn(state.params, obs, critic)
        mask = jax.vmap(match_legal_action_mask)(env)
        masked = mask_logits(logits, mask)
        if sampling_key is None:
            actions = masked.argmax(axis=-1)
        else:
            actions = jax.random.categorical(jax.random.fold_in(sampling_key, t), masked)
        after, _, _, board = jax.vmap(match_step_with_round)(env, actions)
        active = ~env.done
        stats = behavior_metrics(jax.vmap(sample_round)(board, active), actions, active)
        counts = {k: v for k, v in stats.items() if jnp.issubdtype(v.dtype, jnp.integer)}
        counts["plies"] = active.sum()
        counts["plays"] = (active & (actions // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY)).sum()
        if totals is not None:
            counts = jax.tree.map(jnp.add, totals, counts)
        return t + 1, after, counts

    _, final, counts = jax.lax.while_loop(
        lambda carry: (carry[0] < MATCH_SCAN_STEPS) & ~carry[1].done.all(),
        body,
        body((0, initial, None)),
    )
    return final.done.all(), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--matches", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--sample-seed", type=int, help="Sample actions instead of taking argmax")
    args = parser.parse_args()
    if args.matches < 1:
        parser.error("--matches must be positive")
    key = None if args.sample_seed is None else jax.random.PRNGKey(args.sample_seed)
    initial = jax.vmap(match_reset_from)(*match_bank(args.seed, args.matches))
    cfg = load_config(args.checkpoints[0].parent / "config.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    for path in args.checkpoints:
        state = restore_checkpoint(path, template)
        done, counts = evaluate(state, initial, key)
        row = {k: v.tolist() for k, v in counts.items()}
        assert done and row["rounds_completed"] == 3 * args.matches
        assert row["plies"] == row["round_plies"]
        assert sum(row["opened_histogram"]) == 6 * args.matches
        print(
            json.dumps(
                dict(
                    checkpoint=str(path),
                    seed=args.seed,
                    sample_seed=args.sample_seed,
                    matches=args.matches,
                    **row,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
