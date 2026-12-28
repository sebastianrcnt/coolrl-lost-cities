"""Paired first-round interventions at the first proposed fifth expedition.

Use the same deal and step-indexed random draws. After one changed action, the
learner and its opponent resume normal play. Only compare discard when taking
from the same source remains legal; report excluded cases separately.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from opening_arena import checkpoint, load

from lost_cities_jax import opponents as op
from lost_cities_jax.engine import board_score, current_hand_sorted
from lost_cities_jax.types import CARDS_PER_COLOR, MAX_STEPS, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


@jax.jit
def fork(net, rival, env, seats, key, intervention):
    idx = jnp.arange(len(seats))

    def step(carry):
        t, s, finished, meta, points = carry
        who = s.round.to_move.astype(jnp.int32)
        own = who == seats
        mask = jax.vmap(op.match_legal_action_mask)(s)
        obs = jax.vmap(op.match_observation)(s, who)
        logits = op.policy_logits(net, obs, mask)
        if rival is not None:
            logits = jnp.where(own[:, None], logits, op.policy_logits(rival, obs, mask))
        k = jax.random.fold_in(key, t)
        act = jax.random.categorical(k, logits)
        if rival is None:
            act = jnp.where(own, act, op.opponent_actions(s.round, mask, op.BOTS.index("expert4")))
        hand = jax.vmap(current_hand_sorted)(s.round)
        card = hand[idx, act // (N_DRAW_SOURCES * N_PLACE_TYPES)]
        color = card // CARDS_PER_COLOR
        opened = s.round.col_len[idx, seats] > 0
        first = (
            ~finished
            & own
            & (meta[:, 0] == 0)
            & (opened.sum(1) == 4)
            & ~opened[idx, color]
            & (act // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY)
        )
        discard = act + N_DRAW_SOURCES
        possible = mask[idx, jnp.clip(discard, 0, mask.shape[1] - 1)]
        slots = hand % CARDS_PER_COLOR
        ranks = jnp.where(slots >= 3, slots - 1, 0)
        total = jnp.where(hand // CARDS_PER_COLOR == color[:, None], ranks, 0).sum(1)
        bet = card % CARDS_PER_COLOR < 3
        left = 60 - s.round.draw_ptr
        rtop = s.round.col_top[idx, 1 - seats, color]
        rank = jnp.where(bet, 0, card % CARDS_PER_COLOR - 1)
        live = (rank > rtop) | (bet & (rtop == 0))
        info = jnp.stack(
            [
                jnp.ones_like(t + left),
                possible,
                total,
                bet,
                left,
                live,
                card,
                t + jnp.zeros_like(left),
            ],
            1,
        )
        meta = jnp.where(first[:, None], info, meta)
        # Alternative 2: conditional policy over continuing an existing expedition
        # or discarding. Preserve the draw source and use independent choice noise.
        keep = jax.vmap(op.restrict_openings, (0, 0, None))(s.round, mask, 4)
        same = (jnp.arange(mask.shape[1]) % N_DRAW_SOURCES) == (act[:, None] % N_DRAW_SOURCES)
        choices = jnp.where(keep & same, logits, -1.0e9)
        alternate = jax.random.categorical(jax.random.fold_in(k, 123), choices)
        change = first & possible & (intervention != 0)
        move = jnp.where(change, jnp.where(intervention == 1, discard, alternate), act)
        after, _, _, board = jax.vmap(op.match_step_with_round)(s, move)
        ended = board.done & ~finished
        score = jax.vmap(board_score)(board)
        oriented = jnp.stack([score[idx, seats], score[idx, 1 - seats]], 1)
        return t + 1, after, finished | ended, meta, jnp.where(ended[:, None], oriented, points)

    _, _, done, meta, pts = jax.lax.while_loop(
        lambda c: (c[0] < MAX_STEPS) & ~c[2].all(),
        step,
        (
            0,
            env,
            jnp.zeros_like(seats, dtype=bool),
            jnp.zeros((len(seats), 8), jnp.int32),
            jnp.zeros((len(seats), 2), jnp.float32),
        ),
    )
    return meta, pts, done.all()


def conditional(x, mask):
    # Ratio estimate, clustering both seat assignments by deal.
    m = mask.reshape(2, -1).sum(0)
    y = (x * mask).reshape(2, -1).sum(0)
    mu = y.sum() / m.sum()
    err = 1.96 * (y - mu * m).std(ddof=1) * np.sqrt(m.size) / m.sum()
    return [float(mu), float(err)]


def summarize(meta, pts, alt):
    eligible = meta[:, 1].astype(bool)
    delta = (pts - alt).astype(float)
    total, bet, left, live = meta[:, 2:6].T
    out = {"opened": int(meta[:, 0].sum()), "excluded": int(meta[:, 0].sum() - eligible.sum())}
    masks = {
        "all": eligible,
        "under10": total < 10,
        "10to19": (total >= 10) & (total < 20),
        "20plus": total >= 20,
        "late": left <= 10,
        "early": left > 10,
        "rival_live": live == 1,
        "rival_dead": live == 0,
        "bet": bet == 1,
        "number": bet == 0,
    }
    for label, mask in masks.items():
        m = eligible & mask
        if m.sum() < 30:
            continue
        out[label] = dict(
            n=int(m.sum()),
            own=conditional(delta[:, 0], m),
            rival=conditional(delta[:, 1], m),
            lead=conditional(delta[:, 0] - delta[:, 1], m),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+")
    p.add_argument("--seed", type=int, default=20270205)
    p.add_argument("--deals", type=int, default=4096)
    args = p.parse_args()
    root = Path("runs/openstudy/forks")
    root.mkdir(parents=True, exist_ok=True)
    env, seats = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    for name in args.arms:
        net, cap = load(checkpoint(name, 3000))
        if cap != 5:
            raise ValueError("Requires a free policy")
        for opp, rival in (("self", net), ("expert4", None)):
            trials = [jax.device_get(fork(net, rival, env, seats, key, i)) for i in range(3)]
            meta, pts, _ = trials[0]
            for m, a, d in trials:
                assert d
                np.testing.assert_array_equal(m, meta)
                np.testing.assert_array_equal(pts[meta[:, 1] == 0], a[meta[:, 1] == 0])
            result = dict(
                arm=name,
                opponent=opp,
                deals=args.deals,
                seed=args.seed,
                discard=summarize(meta, pts, trials[1][1]),
                conditional=summarize(meta, pts, trials[2][1]),
            )
            path = root / f"{name}_{opp}_{args.seed}.json"
            path.write_text(json.dumps(result, indent=2))
            np.savez_compressed(
                path.with_suffix(".npz"),
                meta=meta,
                pts=pts,
                discard=trials[1][1],
                conditional=trials[2][1],
            )
            print(
                name,
                opp,
                result["discard"].get("all"),
                result["conditional"].get("all"),
                flush=True,
            )


if __name__ == "__main__":
    main()
