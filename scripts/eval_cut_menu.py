"""Held-out unilateral deviation gains after 32 plies of the final round.

The partition is public. The attacking side is a fixed physical seat.
Signs and cells must be computed before selecting a response. No part of
the validation set is used to select policies or estimate their ranking.
"""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from eval_open_solvency import race_limits
from probe_open_witness import hands
from summarize_finish import ci

from lost_cities_jax import opponents as op
from lost_cities_jax.finish import review_endgame
from lost_cities_jax.native import load_native
from lost_cities_jax.types import LOC_P0_BOARD

CUT = 32
MODES = ("raw", "guard", "solvency", "late", "stock", "pile", "transfer", "greedy")
CELLS = 16


@jax.jit
def prefix(net, initial, key):
    def step(carry):
        t, env = carry
        live = (env.round_idx < 2) | (env.round.step_count < CUT)
        actor = env.round.to_move.astype(j.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        raw = jax.random.categorical(jax.random.fold_in(key, t), op.policy_logits(net, obs, mask))
        after = jax.vmap(op.match_step_with_round)(env, raw)[0]
        frozen = jax.tree.map(
            lambda a, b: j.where(live.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), after, env
        )
        return t + 1, frozen

    # At least 44 plies are needed to empty a round's stock.
    _, env = jax.lax.while_loop(
        lambda c: (
            (c[0] < op.MATCH_SCAN_STEPS)
            & ((c[1].round_idx < 2) | (c[1].round.step_count < CUT)).any()
        ),
        step,
        (0, initial),
    )
    count = (env.round.col_len > 0).sum(2)
    cells = []
    for p in (0, 1):
        cells.append(
            (count[:, p] == 5).astype(j.int32)
            + 2 * (count[:, 1 - p] == 5)
            + 4 * (env.round.to_move == p)
            + 8 * (env.round.draw_ptr <= 42)
        )
    return env, j.stack(cells), ((env.round_idx == 2) & (env.round.step_count == CUT)).all()


@jax.jit
def suffix(net, transfer, initial, key, seat, mode):
    rows = j.arange(len(initial.done))
    actions = j.arange(96)

    def step(carry):
        t, env, prior, err = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, mask)
        noise = jax.random.fold_in(key, t)
        raw = jax.random.categorical(noise, logits)
        alt = jax.lax.cond(mode == 6, lambda: op.policy_logits(transfer, obs, mask), lambda: logits)
        cards = hands(env)
        foe = b.card_loc.reshape(-1, 5, 12) == (LOC_P0_BOARD + 1 - actor)[:, None, None]
        draw, pile = jax.vmap(race_limits)(foe, cards, 60 - b.draw_ptr)
        stock = actions % 6 == 0
        limit = j.where(stock, draw[:, actions // 12], pile[:, actions // 12])
        cols = b.col_len[rows, actor]
        new = (j.take_along_axis(cols, cards // 12, axis=1)[:, actions // 12] == 0) & (
            actions % 12 < 6
        )
        late = ((cols > 0).sum(1) == 4) & (b.draw_ptr >= 52)
        block = new & (((mode == 2) & (limit < 20)) | ((mode == 3) & late[:, None]))
        block |= (mode == 4) & ~stock
        block |= (mode == 5) & stock & (mask & ~stock).any(1)[:, None]
        proposal = jax.random.categorical(noise, j.where(block, -j.inf, alt))
        proposal = j.where(mode == 7, logits.argmax(1), proposal)
        review = jax.vmap(review_endgame)(env, proposal, prior, mask)
        own = (actor == seat) & (mode != 0)
        actual = j.where(own, review.action, raw)
        # On a non-attacking turn the signal must describe the executed move.
        public = jax.vmap(review_endgame)(env, raw, prior, mask)
        signal = j.where(own, review.signal & (actual == proposal), public.signal)
        after = jax.vmap(op.match_step_with_round)(env, actual)[0]
        return t + 1, after, signal, err | ((~env.done) & (~mask[rows, actual]))

    zero = j.zeros_like(initial.done)
    _, end, _, bad = jax.lax.while_loop(
        lambda c: (c[0] < 400 - CUT) & ~c[1].done.all(), step, (0, initial, zero, zero)
    )
    scores = jax.vmap(op.match_score)(end)
    return scores[:, 0] - scores[:, 1], end.done.all() & ~bad.any()


def run(cfg, folder):
    folder.mkdir(exist_ok=True, parents=True)
    nets = {}
    for name, (path, u) in cfg["models"].items():
        nets[name], step = load_native(Path(path))
        assert step == 128 * u
    for name in cfg["targets"]:
        for rep in range(cfg["fit"] + cfg["test"]):
            path = folder / f"{name}-{rep}.npz"
            if path.exists():
                continue
            seed = (
                cfg["seed_fit"] + 2 * rep
                if rep < cfg["fit"]
                else cfg["seed_test"] + 2 * (rep - cfg["fit"])
            )
            initial, _ = op.paired_bank(seed, cfg["pairs"])
            key, noise = jax.random.split(jax.random.PRNGKey(seed + 1))
            env, cells, ok = prefix(nets[name], initial, key)
            assert ok
            raw, ok = suffix(nets[name], nets["c65"], env, noise, 0, 0)
            assert ok
            gains = []
            for p in (0, 1):
                seat = [np.zeros_like(raw)]
                for m in range(1, len(MODES)):
                    y, ok = suffix(nets[name], nets["c65"], env, noise, p, m)
                    assert ok
                    seat.append(np.asarray((y - raw) * (1 - 2 * p)))
                gains.append(seat)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, cells=cells, gains=np.array(gains))
            path.with_suffix(".tmp").replace(path)
            print(name, rep, flush=True)


def choose(cells, gains):
    """One policy per seat and cell. Empty training cells use the global choice."""
    global_best = gains.mean((0, 3)).argmax(1)
    local = np.repeat(global_best[:, None], CELLS, axis=1)
    for seat in range(2):
        for k in range(CELLS):
            idx = cells[:, seat] == k
            if idx.any():
                local[seat, k] = gains[:, seat].transpose(0, 2, 1)[idx].mean(0).argmax()
    return global_best, local


def summarize(cfg, folder):
    for name in cfg["targets"]:

        def read(i):
            with np.load(folder / f"{name}-{i}.npz") as z:
                return z["cells"], z["gains"]

        cells, gains = map(
            np.stack, zip(*(read(i) for i in range(cfg["fit"] + cfg["test"])), strict=True)
        )
        n = cfg["fit"]
        fixed, _ = choose(cells[:n], gains[:n])
        partitions = {"own5": 1, "opp5": 2, "turn": 4, "stock18": 8, "both5": 3, "routed": 15}
        rules = {"fixed": fixed}
        for label, bits in partitions.items():
            _, routes = choose(cells[:n] & bits, gains[:n])
            rules[label] = routes[:, np.arange(CELLS) & bits]
        cells, gains = cells[n:], gains[n:]
        assert not gains[:, :, 0].any()
        a = np.arange(len(cells))[:, None]
        b = np.arange(cells.shape[-1])
        ref = gains[:, :, 1].sum(1)
        common = sum(gains[:, p, fixed[p]] for p in range(2))

        def apply_rule(rule):
            return sum(gains[a, p, rule[p, cells[:, p]], b] for p in range(2))

        for mode, x in [
            *((m, gains[:, :, i].sum(1)) for i, m in enumerate(MODES)),
            ("fixed", common),
            *((label, apply_rule(rules[label])) for label in partitions),
        ]:
            yield dict(
                name=name,
                mode=mode,
                fit=n * cells.shape[-1],
                test=x.size,
                estimate=x.mean(),
                half=ci(x),
                vs_guard=(x - ref).mean(),
                guard_half=ci(x - ref),
                vs_fixed=(x - common).mean(),
                fixed_half=ci(x - common),
                choices=json.dumps(rules[mode].tolist()) if mode in rules else "",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    run(cfg, a.folder)
    result = list(summarize(cfg, a.folder))
    with a.folder.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
