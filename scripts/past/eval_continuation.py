"""Evaluate a resumed self-play run against Expert v3 and its starting policy."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.attacker import challenge
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match import match_legal_action_mask, match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import (
    BOTS,
    FIELDS,
    actor_weights,
    evaluate,
    opponent_actions,
    paired_bank,
    paired_estimate,
    policy_logits,
    summarize,
)
from lost_cities_jax.ppo import load_config, restore_checkpoint
from lost_cities_jax.types import CARDS_PER_COLOR, HAND_SIZE, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


@jax.jit
def compare_same_positions(start, final, initial, seats, key):
    """Score both nets on round-one positions reached by the starting net vs Expert v3."""

    def sample(env, t):
        who = env.round.to_move.astype(jnp.int32)
        mask = jax.vmap(match_legal_action_mask)(env)
        obs = jax.vmap(match_observation)(env, who)
        before = policy_logits(start, obs, mask)
        after = policy_logits(final, obs, mask)
        move = jax.random.categorical(jax.random.fold_in(key, t), before)
        rival = opponent_actions(env.round, mask, BOTS.index("expert3"))
        own = who == seats
        action = jnp.where(own, move, rival)
        hand = jax.vmap(current_hand_sorted)(env.round)
        high = hand % CARDS_PER_COLOR >= 9
        shape = (-1, HAND_SIZE, N_PLACE_TYPES, N_DRAW_SOURCES)
        available = own & (high & mask.reshape(shape)[:, :, PLAY, 0]).any(-1)

        def probability(logits):
            play = jax.nn.softmax(logits).reshape(shape)[:, :, PLAY, :].sum(-1)
            return jnp.where(available, (play * high).sum(-1), 0.0)

        return jax.vmap(match_step)(env, action)[0], (
            available,
            probability(before),
            probability(after),
        )

    # The deck starts with 44 cards, so the first 20 actions cannot cross a round boundary.
    _, counts = jax.lax.scan(sample, initial, jnp.arange(20))
    return tuple(x.sum(0) for x in counts)


def measures(lead):
    return {
        "win": paired_estimate(lead > 0),
        "lead": paired_estimate(lead),
        "wdl": [int((lead > 0).sum()), int((lead == 0).sum()), int((lead < 0).sum())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="Resumed run with updateNNNN snapshots"
    )
    parser.add_argument("--start", type=Path, required=True, help="Checkpoint used for --resume")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--sample-seed", type=int, default=20270101)
    parser.add_argument("--deals", type=int, default=4096)
    args = parser.parse_args()
    if args.deals < 2:
        parser.error("At least two deals are required")
    cfg = load_config(args.run / "config.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    initial, seats = paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)
    args.out.mkdir(parents=True, exist_ok=False)
    snapshots = sorted(args.run.glob("update[0-9]*"), key=lambda p: int(p.name[6:]))
    if not snapshots or int(snapshots[-1].name[6:]) != cfg.run.total_updates:
        snapshots.append(args.run / "latest")
    results = {
        "seed": args.seed,
        "sample_seed": args.sample_seed,
        "deals": args.deals,
        "opponent": "expert3",
        "selection": "sample",
        "snapshots": {},
    }
    for path in [args.start, *snapshots]:
        state = restore_checkpoint(path, template)
        update, remainder = divmod(int(state.step), cfg.ppo.epochs * cfg.ppo.minibatches)
        assert remainder == 0
        net = actor_weights(state.params)
        h, lead, done = jax.device_get(evaluate(net, initial, seats, BOTS.index("expert3"), key))
        assert done
        summary = summarize(h, lead)
        data = dict(zip(FIELDS, np.moveaxis(h, -1, 0), strict=True))
        early = data["early_high_played"].mean(1)
        if path == args.start:
            start_update, start_net = update, net
            base_lead, base_early = lead, early
        else:
            offset = cfg.run.total_updates if path.name == "latest" else int(path.name[6:])
            assert update == start_update + offset
        stats = dict(path=str(path), **measures(lead))
        for prefix in ("", "rival_"):
            plays = data[prefix + "early_high_played"]
            choices = data[prefix + "early_high_available"]
            stats[prefix + "high_per_round"] = paired_estimate(plays.mean(1))
            stats[prefix + "high_when_available"] = (
                float(plays.sum() / choices.sum()) if choices.sum() else None
            )
        stats.update(
            change_win=paired_estimate((lead > 0).astype(float) - (base_lead > 0)),
            change_lead=paired_estimate(lead - base_lead),
            change_high=paired_estimate(early - base_early),
            forced=summary["forced"],
            opened=summary["opened"],
            points=summary["points"],
            rival=summary["rival"],
        )
        results["snapshots"][update] = stats
        np.savez_compressed(args.out / f"{update}.npz", history=h, fields=FIELDS, lead=lead)
        print(update, stats, flush=True)
    n, before, after = jax.device_get(compare_same_positions(start_net, net, initial, seats, key))
    assert np.all(n <= 10)
    results["same_positions"] = {
        "eligible_turns": int(n.sum()),
        "start_probability": float(before.sum() / n.sum()) if n.sum() else None,
        "final_probability": float(after.sum() / n.sum()) if n.sum() else None,
        "change_per_round": paired_estimate(after - before),
    }
    np.savez_compressed(args.out / "same_positions.npz", eligible=n, before=before, after=after)
    margins, done = jax.device_get(challenge(net, start_net, initial, seats, key))
    assert done
    results["final_vs_start"] = measures(margins)
    np.save(args.out / "final_vs_start.npy", margins)
    print("Final vs start", results["final_vs_start"], flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
