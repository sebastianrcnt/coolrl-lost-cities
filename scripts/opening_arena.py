"""Paired opening experiments. Apply each policy's training cap or explicitly release it."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import categorical_entropy, load_config, restore_checkpoint

ROOT = Path("runs/openstudy")
ARCHIVE = Path("runs/archive/2026-12-27-pre-docker")
BASE = ARCHIVE / "ppo3000/2026-12-18_004645_continuation/update1000"


def run_dir(name):
    folder = ROOT / name
    if not folder.exists():
        folder = ARCHIVE / "openstudy" / name
    return next(folder.glob("20*_*"), None)


def checkpoint(name, i):
    if name == "base":
        return BASE
    if name == "init":
        return next((ARCHIVE / "opening-init").glob("*_moderate/update3000"))
    if name == "response":
        return ARCHIVE / "response-v3/train/update1000"
    return run_dir(name) / f"update{i:04d}"


def load(path):
    cfg = load_config(path.parent / "config.json")
    state = restore_checkpoint(path, create_match_train_state(cfg, jax.random.PRNGKey(0)))
    return op.actor_weights(state.params), cfg.ppo.opening_limit or 5


def transfer_probability(logits, donor, group):
    """Use the donor's event probability, preserving both conditional distributions."""

    def odds(x):
        return jax.nn.logsumexp(jnp.where(group, x, -1e9), axis=1) - jax.nn.logsumexp(
            jnp.where(group, -1e9, x), axis=1
        )

    return logits + jnp.where(group, (odds(donor) - odds(logits))[:, None], 0.0)


@jax.jit(static_argnames=("track_entropy", "expert"))
def paired(
    net, other, initial, seats, key, cap, other_cap, bias=None, donor=None, *, track_entropy=False,
    expert="expert4",
):
    idx = jnp.arange(len(seats))

    def step(carry):
        t, s, stats, policy = carry
        who = s.round.to_move.astype(jnp.int32)
        own = who == seats
        mask = jax.vmap(op.match_legal_action_mask)(s)
        limit = jnp.where(own, cap, other_cap)
        allowed = jax.vmap(op.restrict_openings)(s.round, mask, limit)
        obs = jax.vmap(op.match_observation)(s, who)

        def scores(actor):
            return op.policy_logits(actor, obs, allowed, state=s, who=who)

        logits = scores(net)
        if bias is not None or donor is not None:
            # Apply only to the focal player's next opening. All draw choices
            # for a given placement receive exactly the same additive shift.
            unopened = jax.vmap(op.current_hand_sorted)(s.round) // op.CARDS_PER_COLOR
            live = s.round.col_len[idx, who] > 0
            first = ~jnp.take_along_axis(live, unopened, axis=1)
            if donor is not None:
                ids = jnp.arange(mask.shape[1])
                slot = ids // (op.N_PLACE_TYPES * op.N_DRAW_SOURCES)
                play = (ids // op.N_DRAW_SOURCES % op.N_PLACE_TYPES) == op.PLAY
                group = allowed & first[:, slot] & play & (live.sum(1) == 4)[:, None]
                logits = transfer_probability(logits, scores(donor), group)
            else:
                shift = first * bias[jnp.minimum(live.sum(1), 4), None]
                actions = logits.reshape(
                    len(idx), op.HAND_SIZE, op.N_PLACE_TYPES, op.N_DRAW_SOURCES
                )
                logits = actions.at[:, :, op.PLAY, :].add(shift[:, :, None]).reshape(logits.shape)
        if other is not None:
            logits = jnp.where(own[:, None], logits, scores(other))
        if track_entropy:
            active = own & ~s.done
            policy += jnp.stack([jnp.where(active, categorical_entropy(logits), 0.0), active], 1)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if other is None:
            if expert == "expert5":
                rival = op.search_actions(s.round, ~s.done & ~own)
            else:
                rival = op.opponent_actions(s.round, mask, op.BOTS.index(expert))
            move = jnp.where(own, move, rival)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, move)
        ended = board.done & ~s.done
        opened = (board.col_len[idx, seats] > 0).sum(1)
        points = jax.vmap(op.expedition_scores)(board)[idx, seats]
        fields = jnp.stack(
            [
                ended,
                opened,
                opened == 5,
                (opened == 3) | (opened == 4),
                opened == 0,
                board.draw_ptr < 60,
                (points < 0).sum(1),
                points.sum(1),
                board.step_count,
                (board.col_len[idx, 1 - seats] > 0).sum(1),
            ],
            axis=1,
        )
        return t + 1, after, stats + jnp.where(ended[:, None], fields, 0), policy

    _, env, stats, policy = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (
            0,
            initial,
            jnp.zeros((len(seats), 10), jnp.int32),
            jnp.zeros((len(seats), 2), jnp.float32) if track_entropy else None,
        ),
    )
    score = jax.vmap(op.match_score)(env)
    if track_entropy:
        return score[idx, seats] - score[idx, 1 - seats], stats, env.done.all(), policy
    return score[idx, seats] - score[idx, 1 - seats], stats, env.done.all()


def record(net, other, bank, key, cap=5, other_cap=5, bias=None, donor=None, *, expert="expert4"):
    x, s, done = jax.device_get(
        paired(net, other, *bank, key, cap, other_cap, bias, donor, expert=expert)
    )
    if not done or not (s[:, 0] == 3).all() or (s[:, 1] > cap * 3).any():
        raise RuntimeError("Invalid match or cap")
    result = dict(
        matches=len(x),
        win=op.paired_estimate(x > 0),
        lead=op.paired_estimate(x),
        draws=int((x == 0).sum()),
        cap=cap,
        other_cap=other_cap,
        points=float(s[:, 7].mean()),
        rival_points=float((s[:, 7] - x).mean()),
    )
    for k, i in [
        ("opened", 1),
        ("five", 2),
        ("three_four", 3),
        ("zero", 4),
        ("forced", 5),
        ("negative", 6),
        ("length", 8),
        ("rival_opened", 9),
    ]:
        result[k] = float(s[:, i].mean() / 3)
    return result, x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+")
    p.add_argument("--steps", type=int, nargs="+", default=list(range(250, 3001, 250)))
    p.add_argument("--deals", type=int, default=512)
    p.add_argument("--seed", type=int, default=20270201)
    p.add_argument("--out", default="curve")
    p.add_argument("--opponents", nargs="+", default=["expert4", "base"])
    p.add_argument("--release", action="store_true")
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    bank = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rivals = {n: load(checkpoint(n, 3000)) if n != "expert4" else (None, 5) for n in args.opponents}
    pending = [(a, i) for i in args.steps for a in args.arms]
    while pending:
        progress = False
        for a, i in pending.copy():
            dest = out / f"{a}_{i:04d}.json"
            if dest.exists():
                pending.remove((a, i))
                continue
            if args.wait:
                run = run_dir(a)
                if not run or not (run / "metrics.jsonl").exists():
                    continue
                if (
                    not (run / "latest").exists()
                    and len((run / "metrics.jsonl").read_text().splitlines()) <= i
                ):
                    if (ROOT / a / "status").exists():
                        raise RuntimeError(f"{a} stopped before {i}")
                    continue
            path = checkpoint(a, i)
            net, cap = load(path)
            result = dict(arm=a, step=i, path=str(path), seed=args.seed, deals=args.deals)
            leads = {}
            for n, (other, rival_cap) in rivals.items():
                result[n], leads[n] = record(net, other, bank, key, cap, rival_cap)
                if cap < 5 and args.release:
                    result[n + "_free"], leads[n + "_free"] = record(
                        net, other, bank, key, 5, rival_cap
                    )
            np.savez_compressed(dest.with_suffix(".npz"), **leads)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(dest)
            print(
                a,
                i,
                [
                    (n, round(result[n]["win"][0] * 100, 2), round(result[n]["opened"], 3))
                    for n in leads
                ],
                flush=True,
            )
            progress = True
            pending.remove((a, i))
        if pending and not progress:
            time.sleep(4)


if __name__ == "__main__":
    main()
