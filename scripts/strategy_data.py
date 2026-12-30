"""Generate fixed legal V4 trajectories and align Pure MLP policies to every ply.

Rows of positions.npz are ordered by (game, round, step), all zero-based. The
state is BEFORE the V4 action. Board columns are in color order, 'opp_' means
the other seat, and margin and previous-round carry are mover minus opponent.
discard is the top card ID per color or -1. loc uses actor observation channels
0..6 (hand, own board, their board, discard top, buried discard, known opposing
hand, unknown). No hidden hand IDs, future cards or deck orders are stored.
mask and d{lambda*100}-{update}.npy share the 96-action order
12 * sorted_hand_slot + 6 * is_discard + draw_source, with 0 for a deck draw.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.bidi import MinimalActor, minimal_features
from lost_cities_jax.engine import board_score
from lost_cities_jax.native import load_native

LAMBDAS = (50, 60, 70, 80, 90, 97)
UPDATES = (250, 500, 750, 1000)


def public_rows(env, *, include_obs=False):
    """Gather mover-view quantities, also checking against the training input."""
    b = env.round
    p = b.to_move.astype(jnp.int32)
    i = jnp.arange(len(p))
    scores = jax.vmap(board_score)(b)
    obs = jax.vmap(op.match_observation)(env, p)
    loc = obs[:, :420].reshape(-1, 60, 7).argmax(-1)
    slots = jnp.arange(12)
    ranks = jnp.where(slots < 3, 0, slots - 1)
    tops = jnp.take_along_axis(b.pile, jnp.maximum(0, b.pile_len - 1)[..., None], -1)
    data = dict(
        game=i,
        round=env.round_idx,
        step=b.step_count,
        player=p,
        deck_remaining=60 - b.draw_ptr,
        carry=env.carry[i, p] - env.carry[i, 1 - p],
        margin=scores[i, p] - scores[i, 1 - p],
        hand=jax.vmap(op.current_hand_sorted)(b),
        loc=loc,
        discard=jnp.where(b.pile_len > 0, tops[..., 0], -1),
        action=jax.vmap(op.expert_v4_action)(b),
    )
    for channel, seat, prefix in ((1, p, ""), (2, 1 - p, "opp_")):
        data[prefix + "top"] = b.col_top[i, seat]
        data[prefix + "length"] = b.col_len[i, seat]
        data[prefix + "wagers"] = b.col_hs[i, seat]
        data[prefix + "sum"] = ((loc == channel).reshape(-1, 5, 12) * ranks).sum(-1)
    rows = {key: a.astype(jnp.int32) for key, a in data.items()}
    rows["mask"] = jax.vmap(op.match_legal_action_mask)(env)
    if include_obs:
        rows["obs"] = obs
    return rows, minimal_features(obs, env.carry, p)


def actor_input(loc, deck_remaining, step, carry, round_idx):
    """Reconstruct the 426 fields in the physical 501-column actor layout."""
    x = jnp.zeros((len(loc), 501), dtype=jnp.float32)
    x = x.at[:, :420].set(jax.nn.one_hot(loc, 7).reshape(-1, 420))
    x = x.at[:, 420].set(deck_remaining / 44.0)
    x = x.at[:, 422].set(step / 400.0)
    x = x.at[:, 454].set(jnp.clip(carry / 75.0, -2.0, 2.0))
    return x.at[:, 464:467].set(jax.nn.one_hot(round_idx, 3))


INPUT_FIELDS = ("loc", "deck_remaining", "step", "carry", "round")


@partial(jax.jit, static_argnames=("include_obs",))
def advance(env, *, include_obs=False):
    rows, expected = public_rows(env, include_obs=include_obs)
    x = actor_input(*(rows[k] for k in INPUT_FIELDS))
    legal = rows["mask"][rows["game"], rows["action"]]
    valid = (jnp.all(jnp.abs(expected - x) < 1e-6, axis=1) & legal) | env.done
    after, _, _, board = jax.vmap(op.match_step_with_round)(env, rows["action"])
    return after, rows, valid.all(), board.done & ~env.done


def collect(matches, seed, *, include_obs=False):
    if matches < 1:
        raise ValueError("At least one game required")
    env = jax.vmap(op.match_reset_from)(*op.match_bank(seed, matches))
    rounds = np.zeros(matches, dtype=int)
    chunks = []
    for _ in range(op.MATCH_SCAN_STEPS):
        live = ~np.asarray(env.done)
        if not live.any():
            break
        env, rows, valid, ends = advance(env, include_obs=include_obs)
        if not valid:
            raise ValueError("Illegal V4 move or actor input mismatch")
        rounds += np.asarray(ends)
        chunks.append({k: np.asarray(v)[live] for k, v in rows.items()})
    if not np.all(rounds == 3) or not env.done.all():
        raise ValueError("Incomplete matches")
    order = np.argsort(np.concatenate([chunk["game"] for chunk in chunks]), kind="stable")
    return {k: np.concatenate([chunk[k] for chunk in chunks])[order] for k in chunks[0]}


@jax.jit
def predict(net, mask, *inputs):
    x = actor_input(*inputs)
    return jax.nn.softmax(op.policy_logits(net.base, x, mask), axis=-1)


def predict_all(net, positions, batch=4096):
    features = [positions[key] for key in INPUT_FIELDS]
    mask = positions["mask"]
    prob = np.empty(mask.shape, dtype=np.float32)
    for start in range(0, len(mask), batch):
        s = slice(start, start + batch)
        prob[s] = predict(net, mask[s], *(v[s] for v in features))
    if not np.isfinite(prob).all() or prob.min() < 0 or np.any(prob[~mask]):
        raise ValueError("Invalid action probability")
    np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-6)
    return prob


def check_native(raw, positions, prob):
    """Independent FP32 reference from raw CUDA buffers on a spread of plies."""
    s = np.linspace(0, len(prob) - 1, min(256, len(prob)), dtype=int)
    x = np.asarray(actor_input(*(positions[key][s] for key in INPUT_FIELDS)))
    count = int.from_bytes(raw[8:12], "little")
    weights = np.frombuffer(raw, dtype="<f4", count=count, offset=44)
    start = 0
    for width in (512, 512, 512, 96):
        end = start + x.shape[1] * width
        y = x @ weights[start:end].reshape(-1, width) + weights[end : end + width]
        x = np.maximum(y, 0) if width != 96 else y
        start = end + width
    logits = np.where(positions["mask"][s], x, -np.inf)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    np.testing.assert_allclose(prob[s], p, atol=2e-5, rtol=1e-5)
    return float(np.abs(prob[s] - p).max())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def infer(root, checkpoints, lambdas, updates):
    path = root / "positions.npz"
    digest = sha256(path)
    with np.load(path) as saved:
        positions = {k: saved[k] for k in (*INPUT_FIELDS, "mask")}
    for lam in lambdas:
        config = (checkpoints / f"d{lam}" / "config.log").read_text().splitlines()[0]
        fields = dict(item.split("=") for item in config.split())
        if not np.isclose(float(fields["gae_lambda"]), lam / 100):
            raise ValueError(f"Wrong GAE lambda for d{lam}")
        for update in updates:
            filename = "state.bin" if update == 1000 else f"state.bin.update{update}"
            checkpoint = checkpoints / f"d{lam}" / filename
            raw = checkpoint.read_bytes()
            net, step = load_native(checkpoint)
            if (
                raw[:8] != b"LCPPO00P"
                or int.from_bytes(raw[32:36], "little") != int(fields["seed"])
                or not isinstance(net, MinimalActor)
                or step != update * 128
            ):
                raise ValueError(f"Unexpected Pure MLP checkpoint {checkpoint}")
            prob = predict_all(net, positions)
            err = check_native(raw, positions, prob)
            dest = root / f"d{lam}-{update}.npy"
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, prob)
            tmp.replace(dest)
            meta = dict(
                checkpoint=str(checkpoint),
                checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                positions_sha256=digest,
                probability_sha256=sha256(dest),
                native_max_error=err,
                rows=len(prob),
            )
            dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"{dest} rows={len(prob)} native_max_error={err:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("collect", "infer"))
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/strategy-d"))
    parser.add_argument("--checkpoints", type=Path, default=Path("runs/tmp/pured"))
    parser.add_argument("--seed", type=int, default=2026123001)
    parser.add_argument("--matches", type=int, default=1024)
    parser.add_argument("--lambdas", type=int, nargs="+", choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--updates", type=int, nargs="+", choices=UPDATES, default=UPDATES)
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.task == "collect":
        rows = collect(args.matches, args.seed)
        path = args.root / "positions.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rows)
        tmp.replace(path)
        meta = dict(
            seed=args.seed, matches=args.matches, rows=len(rows["game"]), sha256=sha256(path)
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(meta)
    else:
        infer(args.root, args.checkpoints, args.lambdas, args.updates)


if __name__ == "__main__":
    main()
