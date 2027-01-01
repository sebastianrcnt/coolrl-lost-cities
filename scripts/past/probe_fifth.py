"""Measure the first and repeated chances to start a fifth color against Expert v4."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp

from lost_cities_jax import opponents as op
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, restore_checkpoint
from lost_cities_jax.types import CARDS_PER_COLOR, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


def opening_actions(s, legal):
    opened = s.col_len[s.to_move] > 0
    colors = current_hand_sorted(s) // CARDS_PER_COLOR
    slots = legal.reshape((-1, N_PLACE_TYPES, N_DRAW_SOURCES))
    return (
        slots
        & (~opened[colors])[:, None, None]
        & (jnp.arange(N_PLACE_TYPES) == PLAY)[None, :, None]
        & (opened.sum() == 4)
    ).reshape(-1)


@jax.jit
def measure(net, initial, seats, key):
    def step(carry):
        t, env, n, counts = carry
        actor = env.round.to_move.astype(jnp.int32)
        own = (actor == seats) & ~env.done
        mask = jax.vmap(op.match_legal_action_mask)(env)
        logits = op.policy_logits(
            net, jax.vmap(op.match_observation)(env, actor), mask, state=env, who=actor
        )
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        action = jnp.where(
            own, move, op.opponent_actions(env.round, mask, op.BOTS.index("expert4"))
        )
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, action)
        fifth = jax.vmap(opening_actions)(env.round, mask)
        opportunity = own & fifth.any(1)
        first = opportunity & (n == 0)
        idx = jnp.arange(len(seats))
        chosen = opportunity & fifth[idx, move]
        top = fifth[idx, jnp.argmax(logits, 1)]
        prob = (jax.nn.softmax(logits) * fifth).sum(1)
        uniform = fifth.sum(1) / jnp.maximum(mask.sum(1), 1)
        ended = board.done & ~env.done
        events = jnp.stack(
            [
                ended,
                first,
                first * prob,
                first * uniform,
                first & top,
                first & chosen,
                opportunity,
                chosen,
                chosen & (n < 3),
                ended & (board.col_len[idx, seats] > 0).all(1),
            ]
        )
        return t + 1, after, jnp.where(ended, 0, n + opportunity), counts + events.sum(1)

    _, env, _, counts = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, jnp.zeros_like(seats), jnp.zeros(10)),
    )
    return counts, env.done.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    template = create_match_train_state(
        load_config(args.paths[0].parent / "config.json"), jax.random.PRNGKey(0)
    )
    env, seats = op.paired_bank(20270118, 1024)
    for path in [None, *args.paths]:
        net = (
            op.actor_weights(restore_checkpoint(path, template).params)
            if path is not None
            else jax.tree.map(jnp.zeros_like, op.actor_weights(template.params))
        )
        v, done = jax.device_get(measure(net, env, seats, jax.random.PRNGKey(20270119)))
        assert done and v[0] == 3 * len(seats) and v[7] == v[9]
        print(
            json.dumps(
                dict(
                    path=str(path) if path else "uniform",
                    rounds=int(v[0]),
                    eligible=int(v[1]),
                    first_prob=float(v[2] / v[1]),
                    uniform=float(v[3] / v[1]),
                    top=float(v[4] / v[1]),
                    first_actual=float(v[5] / v[1]),
                    mean_chances=float(v[6] / v[1]),
                    within_three=float(v[8] / v[1]),
                    five=float(v[7] / v[0]),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
