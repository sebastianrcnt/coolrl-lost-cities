"""Time short R-NaD training runs with a fixed 8192 actions per gradient step."""

import argparse
import json
import statistics
import time

import jax

from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights
from lost_cities_jax.ppo import load_config
from lost_cities_jax.rnad import References, make_iteration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+", help="games:precision, e.g. 512:default 2048:tensorfloat32")
    args = p.parse_args()
    for case in args.cases:
        games, precision, *options = case.split(":")
        cfg = load_config("configs/borealis.yaml")
        cfg.ppo.batch_games = int(games)
        assert 8192 % int(games) == 0
        cfg.ppo.rollout_steps = 8192 // int(games)
        cfg.ppo.learning_rate = 1e-4
        jax.config.update(
            "jax_default_matmul_precision", None if precision == "default" else precision
        )
        key, init, reset = jax.random.split(jax.random.PRNGKey(20260715), 3)
        state = create_match_train_state(cfg, init)
        net = actor_weights(state.params)
        env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset, cfg.ppo.batch_games))
        carry = (state, References(net, net, net), env, key)
        iteration = make_iteration(cfg, compact="compact" in options)
        durations = []
        for i in range(55):
            start = time.perf_counter()
            carry, metrics = iteration(carry)
            row = {k: v.item() for k, v in jax.device_get(metrics).items()}
            durations.append(time.perf_counter() - start)
            assert row["actions"] == 131072 and 0 < row["entropy"] < 5
            if i in (0, 54):
                print(
                    json.dumps(
                        dict(
                            case=case,
                            i=i,
                            first=durations[0],
                            **row,
                            mean=statistics.mean(durations[5:] or durations),
                            median=statistics.median(durations[5:] or durations),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
