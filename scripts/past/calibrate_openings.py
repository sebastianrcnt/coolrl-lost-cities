"""Calibrate exploratory starting policies on self-play rounds before any PPO update."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opening_init import opening_init
from lost_cities_jax.ppo import load_config, save_checkpoint


@jax.jit
def measure(net, env, key, cap=None):
    def step(carry):
        t, s, hist = carry
        who = s.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(s)
        if cap is not None:
            mask = jax.vmap(op.restrict_openings, (0, 0, None))(s.round, mask, cap)
        logits = op.policy_logits(net, jax.vmap(op.match_observation)(s, who), mask)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, move)
        ended = ~s.done & board.done
        opened = (board.col_len > 0).sum(-1)
        return (
            t + 1,
            after,
            hist + ((opened[:, :, None] == jnp.arange(6)) & ended[:, None, None]).sum((0, 1)),
        )

    _, final, hist = jax.lax.while_loop(
        lambda x: (x[0] < op.MATCH_SCAN_STEPS) & ~x[1].done.all(),
        step,
        (0, env, jnp.zeros(6, jnp.int32)),
    )
    return hist, final.done.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cfg = load_config("configs/borealis.yaml")
    cfg.run.total_updates = 3000
    cfg.run.checkpoint_every = 0
    cfg.run.artifact_root = str(args.root)
    init = create_match_train_state(cfg, jax.random.split(jax.random.PRNGKey(cfg.run.seed), 3)[1])
    env, _ = op.paired_bank(20270125, 512)
    check, _ = op.paired_bank(20270127, 1024)

    def evaluate(params, validate=False):
        hist, done = jax.device_get(
            measure(
                op.actor_weights(params),
                check if validate else env,
                jax.random.PRNGKey(20270128 if validate else 20270126),
            )
        )
        assert done and hist.sum() == (12288 if validate else 6144)
        return dict(mean=float(np.average(np.arange(6), weights=hist)), hist=hist.tolist())

    print("random", evaluate(init.params, True), flush=True)
    arms = {}
    for name, target in [("control", None), ("moderate", 3.5), ("low", 1.5)]:
        lo, hi = 0.0, 9.0
        for _ in range(10):
            penalty = (lo + hi) / 2 if target else 0.0
            params = opening_init(init.params, penalty)
            r = evaluate(params)
            print(name, penalty, r, flush=True)
            if not target or abs(r["mean"] - target) < 0.06:
                break
            if r["mean"] > target:
                lo = penalty
            else:
                hi = penalty
        validation = evaluate(params, True)
        if target and abs(validation["mean"] - target) > 0.3:
            raise ValueError(validation)
        cfg.run.experiment_name = name
        save_checkpoint(args.root / "initial" / name, init.replace(params=params), cfg)
        (args.root / f"{name}.json").write_text(json.dumps(asdict(cfg), indent=2))
        arms[name] = dict(penalty=penalty, validation=validation)
        print("validated", name, arms[name], flush=True)
    (args.root / "initial.json").write_text(json.dumps(arms, indent=2))


if __name__ == "__main__":
    main()
