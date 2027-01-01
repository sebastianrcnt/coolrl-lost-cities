"""Check and score docs/plans/bonus-exposure.md and docs/plans/bonus-balanced.md.

    capacity   supervised training on start positions (stage 0, GPU)
    pairs      paired questions (CPU is enough)
    matches    every arm against V4, V5 and the same seed of the first arm (GPU)
    natural    bonus decisions in self-play of the first arm (GPU)

Run folders are ROOT/ARM-SEED/*/. Everything prints or writes JSON lines.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from lost_cities_jax import opponents as op
from lost_cities_jax.engine import legal_action_mask
from lost_cities_jax.match import N_ROUNDS
from lost_cities_jax.match_obs import MATCH_CRITIC_OBS_DIM
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, mask_logits, save_checkpoint
from lost_cities_jax.types import LOC_P0_BOARD
from scripts import bonus_starts
from scripts import one_sided_pairs as osp

ROOT = Path("runs/tmp/exposure")
ARMS = ("none", "control", "bonus")
SEEDS = (11, 12, 13, 14, 15)
DEALS, DEAL_SEED, SAMPLE_SEED = 4096, 2026122701, 2026122702
SEARCH_DEALS = 512  # V5 searches, so it plays fewer deals, as in earlier reports


def run_folder(root, arm, seed):
    (path,) = (root / f"{arm}-{seed}").glob("*/config.json")
    return path.parent


def generated(root, name):
    with np.load(root / "starts" / f"{name}.npz") as saved:
        data = dict(saved)
    rows = bonus_starts.views(data)
    return dict(
        obs=rows["obs"], carry=rows["carry"], mask=rows["mask"] & osp.STOCK, answer=data["answer"]
    )


def solved(prob, answer):
    """Off, on and pair hits of rows that alternate off and on."""
    hit = prob.argmax(1) == answer
    return dict(off=hit[::2].mean(), on=hit[1::2].mean(), pair=(hit[::2] & hit[1::2]).mean())


def by_case(kind, prob, answer):
    """``solved`` for each kind of pair, which make() deals in turn."""
    cases = bonus_starts.CYCLE[kind]
    case = np.arange(len(answer)) // 2 % len(cases)
    names = {bonus_starts.FLIP: "flip", bonus_starts.TARGET: "target", bonus_starts.OTHER: "other"}
    return {names[c]: solved(prob[case == i], answer[case == i]) for i, c in enumerate(cases)}


# Stage 0 -------------------------------------------------------------------------


def capacity(args):
    cfg = load_config("configs/borealis-colors.yaml")
    cfg.run.seed = args.seed
    out = args.root / args.name
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    parts = [generated(args.root, name) for name in args.positions]
    train = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    held = generated(args.root, f"{args.positions[0]}-heldout")
    key, init = jax.random.split(jax.random.PRNGKey(args.seed))
    state = create_match_train_state(cfg, init)
    data = {k: jnp.asarray(train[k]) for k in ("obs", "mask", "answer")}
    no_critic = jnp.zeros((1, MATCH_CRITIC_OBS_DIM))

    def loss(params, rows):
        logits = state.apply_fn(params, data["obs"][rows], no_critic)[0]
        logits = mask_logits(logits, data["mask"][rows])
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, data["answer"][rows])
        return losses.mean()

    @jax.jit
    def steps(state, key):
        def one(state, key):
            rows = jax.random.randint(key, (args.batch,), 0, len(data["answer"]))
            value, grads = jax.value_and_grad(loss)(state.params, rows)
            return state.apply_gradients(grads=grads), value

        return jax.lax.scan(one, state, jax.random.split(key, 500))

    @jax.jit
    def predict(params, obs, mask):
        return jax.nn.softmax(mask_logits(state.apply_fn(params, obs, no_critic)[0], mask))

    for block in range(args.steps // 500):
        state, losses = steps(state, jax.random.fold_in(key, block))
        # Only fresh generated positions are watched. The benchmark is read once, afterwards.
        p = np.asarray(predict(state.params, held["obs"], held["mask"]))
        cases = by_case(args.positions[0], p, held["answer"])
        row = {case: float(x["pair"]) for case, x in cases.items()}
        print(
            json.dumps(dict(step=500 * (block + 1), loss=float(losses.mean()), **row)), flush=True
        )
    save_checkpoint(out / "update1000", state, cfg)


# Paired questions ------------------------------------------------------------------


def pairs(args):
    from scripts.strategy_bench import infer

    keys, inputs = osp.load_banks(osp.REPO / "runs/tmp/one-sided", osp.REPO / "runs/tmp/lc-v1/test")
    held = keys.pop("stay")
    size = (len(inputs["mask"]) - len(held["mask"])) // 4
    kinds = [k for k in bonus_starts.CYCLE if (args.root / f"starts/{k}-heldout.npz").exists()]
    extra = {k: generated(args.root, f"{k}-heldout") for k in kinds}
    sizes = [len(inputs["mask"]), *(len(x["mask"]) for x in extra.values())]
    inputs = {k: np.concatenate([inputs[k], *(x[k] for x in extra.values())]) for k in inputs}
    with args.output.open("w") as stream:
        for name, folder, update in args.models:
            prob, identity = infer(inputs, folder / f"update{update:04d}")
            osp.validate(prob, inputs["mask"])
            tag = dict(model=name, update=update, sha256=identity)
            for i, (bank, cases) in enumerate(keys.items()):
                free, forced = prob[2 * i * size :][:size], prob[(2 * i + 1) * size :][:size]
                for kind, row, _ in osp.grade(cases, free, forced):
                    row = {k: row[k] for k in ("off", "on", "pair", "free_pair", "same_action")}
                    stream.write(json.dumps(dict(**tag, bank=bank, type=kind, **row)) + "\n")
            stay = prob[4 * size : sizes[0]]
            for kind in osp.CONCEPT:
                row = osp.stay_row(held, stay, kind)
                keep = (
                    "stay_pair",
                    "stay_changed",
                    "stay_pair_other_best",
                    "stay_pair_target_best",
                )
                row = {k: row[k] for k in keep}
                stream.write(json.dumps(dict(**tag, bank="stay", type=kind, **row)) + "\n")
            start = sizes[0]
            for kind, x in extra.items():
                p = prob[start : start + len(x["mask"])]
                start += len(p)
                for case, row in by_case(kind, p, x["answer"]).items():
                    row = {k: float(v) for k, v in row.items()}
                    row = dict(**tag, bank="like-training", type=f"{kind}-{case}", **row)
                    stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(name, update, flush=True)


# Matches ----------------------------------------------------------------------------


def matches(args):
    from scripts.pure_arena import play, summarize
    from scripts.strategy_bench import load_run

    key = jax.random.PRNGKey(SAMPLE_SEED)
    done = set()
    if args.output.exists():
        rows = map(json.loads, args.output.read_text().splitlines())
        done = {(r["arm"], r["seed"], r["opponent"]) for r in rows}
    for seed in args.seeds:
        at = f"update{args.updates[-1]:04d}"
        nets = {arm: load_run(run_folder(args.root, arm, seed) / at)[0] for arm in args.arms}
        games = [(arm, bot, None) for arm in args.arms for bot in ("v4", "v5")]
        games += [(arm, args.arms[0], args.arms[0]) for arm in args.arms[1:]]
        for arm, name, rival in games:
            if (arm, seed, name) in done:
                continue
            env, seats = op.paired_bank(DEAL_SEED, SEARCH_DEALS if name == "v5" else DEALS)
            kind, other = ("direct", nets[rival]) if rival else (name, None)
            valid, totals, margin = play(nets[arm], env, seats, key, kind, other=other)
            if not valid:
                raise RuntimeError(f"Invalid evaluation {arm} {seed} {name}")
            row = summarize(np.asarray(totals), np.asarray(margin))
            row = {k: v if v is None else float(v) for k, v in row.items()}
            with args.output.open("a") as stream:
                stream.write(json.dumps(dict(arm=arm, seed=seed, opponent=name, **row)) + "\n")
            print(arm, seed, name, row["win"], row["margin"], flush=True)


# Natural exposure --------------------------------------------------------------------


def bonus_decisions(board):
    """Can the mover play an eighth card, and does it change the best last-card ending?"""
    who = board.to_move.astype(jnp.int32)
    hand = op.current_hand_sorted(board).astype(jnp.int32)
    playable = legal_action_mask(board)[::12]
    before = op.expedition_scores(board)[who].sum()

    def gain(card):
        after = board._replace(
            card_loc=board.card_loc.at[card].set((LOC_P0_BOARD + who).astype(board.card_loc.dtype)),
            col_len=board.col_len.at[who, card // 12].add(1),
            col_hs=board.col_hs.at[who, card // 12].add((card % 12 < 3).astype(board.col_hs.dtype)),
        )
        return op.expedition_scores(after)[who].sum() - before

    full = jnp.where(playable, jax.vmap(gain)(hand % op.N_CARDS), -1000)
    eighth = playable & (board.col_len[who, hand % op.N_CARDS // 12] == 7)

    # Discarding is always possible and worth zero. Both best sets may hold ties.
    def best(x):
        x = jnp.append(x, 0)
        return x == x.max()

    last = board.draw_ptr == op.N_CARDS - 1
    flips = last & ~(best(full) & best(full - 20 * eighth)).any()
    return eighth.any(), last, flips


@jax.jit
def self_play(net, env, key):
    """Turns, eighth-card turns, last-card turns, flips, and rounds that had a flip."""
    n = len(env.done)

    def step(carry):
        t, env, counts, seen = carry
        live = ~env.done
        who = env.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, who)
        logits = op.policy_logits(net, obs, mask, state=env, who=who)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        eighth, last, flips = (x & live for x in jax.vmap(bonus_decisions)(env.round))
        counts += jnp.stack([x.sum() for x in (live, eighth, last, flips)])
        seen = seen.at[jnp.arange(n), jnp.minimum(env.round_idx, N_ROUNDS - 1)].max(flips)
        env = jax.vmap(op.match_step_with_round)(env, move)[0]
        return t + 1, env, counts, seen

    start = (0, env, jnp.zeros(4, jnp.int32), jnp.zeros((n, N_ROUNDS), bool))
    _, env, counts, seen = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(), step, start
    )
    return env.done.all(), counts, seen.sum()


def natural(args):
    from scripts.strategy_bench import load_run

    env = jax.vmap(op.match_reset_from)(*op.match_bank(DEAL_SEED, DEALS))
    with args.output.open("w") as stream:
        for seed in args.seeds:
            net = load_run(
                run_folder(args.root, args.arms[0], seed) / f"update{args.updates[-1]:04d}"
            )[0]
            done, counts, rounds = self_play(net, env, jax.random.PRNGKey(SAMPLE_SEED))
            if not done:
                raise RuntimeError("Incomplete self-play")
            names = ("turns", "eighth_turns", "last_card_turns", "flips")
            row = dict(seed=seed, matches=DEALS, **dict(zip(names, map(int, counts))))
            row = json.dumps(dict(**row, rounds_with_flip=int(rounds)))
            stream.write(row + "\n")
            print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("capacity", "pairs", "matches", "natural"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--updates", type=int, nargs="+", default=[1000])
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--positions", nargs="+", default=["bonus"], help="Stage 0 files")
    parser.add_argument("--name", default="capacity", help="Stage 0 folder")
    parser.add_argument("--capacity", action="store_true", help="Score the stage 0 model")
    args = parser.parse_args()
    if args.task == "pairs":
        if args.capacity:
            args.models = [(args.name, args.root / args.name, 1000)]
        else:
            args.models = [
                (f"{arm}-{seed}", run_folder(args.root, arm, seed), update)
                for seed in args.seeds
                for arm in args.arms
                for update in args.updates
            ]
    globals()[args.task](args)


if __name__ == "__main__":
    main()
