"""Frequency of endgame witnesses on unmodified third-round trajectories.

Opponent hand is used **only** to label the realized point opportunity
after a pile draw. It cannot influence actions, observation or termination.
Counts are decision visits unless the column name starts with 'games_'.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.action_review import play_deltas
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.finish import review_endgame
from lost_cities_jax.native import load_native


def available(b, first):
    ranks = 12 * j.arange(5)[:, None] + j.arange(first + 1, 12)
    held = b.card_loc[ranks] == b.to_move + 1
    return (held.all(1) & (b.col_len[b.to_move] == 0)).any()


def opportunities(b, mask):
    cards = current_hand_sorted(b)
    delta, _ = play_deltas(b, cards)
    gains = j.where(mask[::12], j.maximum(delta, 0), 0)
    return gains.max(), j.where(b.hand_public[cards], gains, 0).max()


FIELDS = (
    "one pile gift public gift_points public_points wrong_one open_one "
    "two open_two failed_finance three three_four triple locked safe "
    "four four_four quartet switch3 switch4 illegal"
).split()


@partial(jax.jit, static_argnames=("selfplay",))
def play(net, rival, initial, seats, key, *, selfplay):
    rows = j.arange(len(seats))

    def step(carry):
        t, env, counts = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = actor == seats
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal)
        if rival is not None:
            logits = j.where(own[:, None], logits, op.policy_logits(rival, obs, legal))
        raw = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if rival is None and not selfplay:
            raw = j.where(own, raw, op.opponent_actions(b, legal, op.BOTS.index("expert4")))
        end = jax.vmap(op.match_step_with_round)(env, raw)[0]
        rev = jax.vmap(review_endgame)(env, raw, j.zeros_like(own), legal)
        last = own & ~env.done & (env.round_idx == 2)
        one = last & (b.draw_ptr == 59)
        two = last & (b.draw_ptr == 58)
        three = last & (b.draw_ptr == 57)
        four = last & (b.draw_ptr == 56)
        pile = one & ~rev.stock & ~end.done
        best, known = jax.vmap(opportunities)(end.round, jax.vmap(op.match_legal_action_mask)(end))
        opened = b.col_len[rows, actor] > 0
        num4 = opened.sum(1) == 4
        closed = ((b.col_top == 10) | (b.col_len == 0)).all(2)
        frozen = closed[rows, actor]
        foe = closed[rows, 1 - actor]
        triple = jax.vmap(lambda a: available(a, 8))(b)
        quartet = jax.vmap(lambda a: available(a, 7))(b)
        supply = b.pile_len.sum(1)
        ready3 = three & triple & (supply >= 2) & (b.step_count <= 395)
        ready4 = four & quartet & (supply >= 3) & (b.step_count <= 393)
        data = j.stack(
            [
                one,
                pile,
                pile & (best > 0),
                pile & (known > 0),
                pile * best,
                pile * known,
                one & (rev.gap > 0),
                one & rev.opening,
                two,
                two & rev.opening,
                two & rev.opening & (rev.signal | rev.stock),
                three,
                three & num4,
                ready3,
                ready3 & frozen,
                ready3 & foe,
                four,
                four & num4,
                ready4,
                ready3 & num4 & frozen & quartet,
                ready4 & num4 & frozen,
                ~env.done & ~legal[rows, raw],
            ],
            1,
        )
        return t + 1, end, counts + data

    _, end, counts = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((len(seats), len(FIELDS)), j.int32)),
    )
    scores = jax.vmap(op.match_score)(end)
    return end.done.all(), scores[rows, seats] - scores[rows, 1 - seats], counts


def run(cfg, folder):
    nets = {}
    for name, (path, u) in cfg["models"].items():
        nets[name], steps = load_native(Path(path))
        assert steps == 128 * u
    sums = np.zeros((len(cfg["games"]), 2, len(FIELDS)), np.int64)
    diff = np.zeros((len(cfg["games"]), 3), dtype=np.int64)
    for rep in range(cfg["reps"]):
        seed = cfg["seed"] + 2 * rep
        bank = op.paired_bank(seed, cfg["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for z, (name, opp) in enumerate(cfg["games"]):
            rival = None if opp in (name, "v4") else nets[opp]
            ok, margins, data = jax.device_get(
                play(nets[name], rival, *bank, key, selfplay=opp == name)
            )
            with np.load(folder / f"{name}-{opp}-{rep:03d}.npz") as f:
                diff[z] += [
                    (margins != f["scores"][0]).sum(),
                    (data[:, 7] != f["stats"][:, 5]).sum(),
                    (data[:, 10] != f["stats"][:, 2] + f["stats"][:, 4]).sum(),
                ]
            assert ok and not data[:, -1].any()
            assert (data[:, 3] <= data[:, 2]).all()
            sums[z, 0] += data.sum(0)
            sums[z, 1] += (data > 0).sum(0)
        print("compared", rep, flush=True)
    for (name, opp), (visits, games), d in zip(cfg["games"], sums, diff, strict=True):
        record = dict(name=name, opponent=opp, n=2 * cfg["pairs"] * cfg["reps"])
        for key, count, hits in zip(FIELDS, visits, games, strict=True):
            record[key] = count
            record["games_" + key] = hits
        record.update(margin_diff=d[0], open_diff=d[1], finance_diff=d[2])
        yield record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    rows = list(run(json.loads(a.config.read_text()), a.config.with_suffix("")))
    with a.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
