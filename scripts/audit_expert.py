"""Compare Expert v3 with and without last-draw correction on paired deals."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.action_review import review_action
from lost_cities_jax.expert import expert_v3_action
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, restore_checkpoint

FIELDS = ("final_draws", "misses", "lost_points", "pile_draws", "newly_blocked")


@jax.jit
def audit(net, initial, seats, key, correct):
    def step(carry):
        t, env, counts = carry
        who = env.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        logits = op.policy_logits(net, jax.vmap(op.match_observation)(env, who), mask)
        choice = jax.random.categorical(jax.random.fold_in(key, t), logits)
        raw = jax.vmap(expert_v3_action)(env.round)
        proposed = jnp.where(who == seats, choice, raw)
        review = jax.vmap(review_action)(env.round, proposed)
        action = jnp.where(correct & (who != seats), review.corrected, proposed)
        after = jax.vmap(op.match_step_with_round)(env, action)[0]
        events = jnp.stack(
            [
                review.final_draw,
                review.lost_points > 0,
                review.lost_points,
                review.pile_draw,
                review.newly_blocked,
            ],
            axis=1,
        )
        active = ~env.done[:, None] & jnp.stack([who != seats, who == seats], axis=1)
        return t + 1, after, counts + jnp.where(active[:, :, None], events[:, None, :], 0).sum(0)

    _, final, counts = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, jnp.zeros((2, len(FIELDS)), jnp.int32)),
    )
    scores = jax.vmap(op.match_score)(final)
    idx = jnp.arange(len(seats))
    return scores[idx, 1 - seats] - scores[idx, seats], counts, final.done.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--sample-seed", type=int, default=20270101)
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--config", type=Path, help="Shared config for compatible checkpoints")
    args = parser.parse_args()
    if args.deals < 2:
        parser.error("need at least two deals")
    initial, seats = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)
    for path in args.checkpoints:
        cfg = load_config(args.config or path.parent / "config.json")
        template = create_match_train_state(cfg, jax.random.PRNGKey(0))
        net = op.actor_weights(restore_checkpoint(path, template).params)
        base, counts, done = jax.device_get(audit(net, initial, seats, key, False))
        fixed, _, finished = jax.device_get(audit(net, initial, seats, key, True))
        if not (done and finished):
            raise RuntimeError("incomplete matches")
        wins = (fixed > 0).astype(int) - (base > 0)
        print(
            json.dumps(
                dict(
                    checkpoint=str(path),
                    seed=args.seed,
                    sample_seed=args.sample_seed,
                    matches=len(base),
                    baseline=dict(zip(FIELDS, counts[0].tolist(), strict=True)),
                    ppo=dict(zip(FIELDS, counts[1].tolist(), strict=True)),
                    ppo_wins=int(np.sum(base < 0)),
                    expert_wins=[int(np.sum(x > 0)) for x in (base, fixed)],
                    win_delta_95=op.paired_estimate(wins),
                    lead_delta_95=op.paired_estimate(fixed - base),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
