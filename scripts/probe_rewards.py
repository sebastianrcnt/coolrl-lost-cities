"""Compare second- and third-round opening probabilities across leads with the same cards."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.expert import expert_v4_action
from lost_cities_jax.match import match_legal_action_mask, match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights, paired_bank, policy_logits
from lost_cities_jax.ppo import load_config, restore_checkpoint
from lost_cities_jax.types import CARDS_PER_COLOR, HAND_SIZE, N_DRAW_SOURCES, PLAY


@jax.jit
def probe(net, env, margin, round_idx):
    # The leader moves first. For the trailing player fix the leader's move to Expert v4.
    leader = env.round.to_move
    env = env._replace(
        round_idx=jnp.full_like(env.round_idx, round_idx),
        carry=jax.nn.one_hot(leader, 2, dtype=jnp.int32) * jnp.abs(margin),
    )
    env = jax.lax.cond(
        margin < 0,
        lambda e: jax.vmap(match_step)(e, jax.vmap(expert_v4_action)(e.round))[0],
        lambda e: e,
        env,
    )
    mask = jax.vmap(match_legal_action_mask)(env)
    obs = jax.vmap(match_observation)(env, env.round.to_move)
    probs = jax.nn.softmax(policy_logits(net, obs, mask), axis=-1)
    play = probs.reshape(-1, HAND_SIZE, 2, N_DRAW_SOURCES)[:, :, PLAY].sum(-1)
    wagers = jax.vmap(current_hand_sorted)(env.round) % CARDS_PER_COLOR < 3
    return jnp.stack([play.sum(1), (play * wagers).sum(1)], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    env, _ = paired_bank(20270122, 4096)
    env = jax.tree.map(lambda x: x[:4096], env)
    t = create_match_train_state(
        load_config(args.paths[0].parent / "config.json"), jax.random.PRNGKey(0)
    )
    for path in args.paths:
        net = actor_weights(restore_checkpoint(path, t).params)
        for idx in (1, 2):
            data = {m: np.asarray(probe(net, env, m, idx)) for m in (-80, -40, -10, 10, 40, 80)}
            result = {m: v.mean(0, dtype=np.float64).tolist() for m, v in data.items()}
            changes = {}
            for side in (-1, 1):
                diff = data[80 * side] - data[10 * side]
                changes[side] = dict(
                    mean=diff.mean(0).tolist(),
                    halfwidth=(1.96 * diff.std(0, ddof=1) / np.sqrt(len(diff))).tolist(),
                )
            print(
                json.dumps(
                    dict(path=str(path), round=idx + 1, opening_and_wager=result, changes=changes)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
