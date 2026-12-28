"""Public upper bounds on the score of a new expedition.

Mask only the acting focal player's newly opened colors. Reuse seats, deals
and per-turn noise. For raw play attribute losses to opening order, using
the upper bound at opening time, prior to all subsequent decisions.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import card_rank, hands
from summarize_finish import ci

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native
from lost_cities_jax.types import LOC_P0_BOARD

MODES = ("raw", "fifth", "all", "high")
FIELDS = (
    "opens",
    "negative",
    "certain",
    "high",
    "opponent35",
    "lost",
    "certain_lost",
    "late",
    "early",
    "first_wager",
    "minimum_piles",
    "actual_piles",
    "tight",
    "needs_multiple",
    "race_risk",
    "race_recovered",
)


def race_limits(foe, cards, stock):
    """Rank sum upper bounds if the opponent draws stock on every move.

    After the opening draw, the opponent can take the last card, leaving
    at most remaining_stock - 1 own plays. Keeping only the largest ranks
    ignores whether we can ever get them.
    """
    rank = card_rank(cards)
    ranks = j.arange(10, 1, -1)
    free = ~foe[(cards // 12)[:, None], ranks + 1] & (ranks > rank[:, None])
    index = j.cumsum(free, axis=1)

    def limit(remaining):
        return rank + j.where(free & (index < remaining), ranks, 0).sum(1)

    return limit(stock - 1), limit(stock)


def ceilings(foe, cards):
    """Maximum available rank sum after each possible opening, ignoring time."""
    r = card_rank(cards)
    ranks = j.arange(2, 11)
    taken = foe[(cards // 12)[:, None], ranks + 1]
    return r + j.where((ranks > r[:, None]) & ~taken, ranks, 0).sum(1)


def delay_needed(foe, card, remaining):
    """Lower bound on future opponent pile draws for a recoverable opening.

    A rank sum below 20 even with all available cards gets sentinel 400.
    """
    rank = card_rank(card)
    ranks = j.arange(10, 1, -1)
    free = ~foe[card // 12, ranks + 1] & (ranks > rank)
    total = rank + j.cumsum(j.where(free, ranks, 0))
    needed = j.cumsum(free)[j.argmax(total >= 20)]
    return j.where(total[-1] < 20, 400, j.maximum(0, needed - j.maximum(remaining - 1, 0)))


@partial(jax.jit, static_argnames=("selfplay",))
def arena(net, rival, initial, seats, key, mode, *, selfplay):
    rows = j.arange(len(seats))
    actions = j.arange(96)

    def step(carry):
        t, env, book, total, changed, errors = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = (actor == seats) & ~env.done
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal)
        if rival is not None:
            logits = j.where(own[:, None], logits, op.policy_logits(rival, obs, legal))
        cards = hands(env)
        cols = b.col_len[rows, actor]
        ordinal = (cols > 0).sum(1) + 1
        new = j.take_along_axis(cols, cards // 12, axis=1) == 0
        foe = b.card_loc.reshape(-1, 5, 12) == (LOC_P0_BOARD + 1 - actor)[:, None, None]
        bound = jax.vmap(ceilings)(foe, cards)
        ban = ((mode == 2) | ((mode == 1) & (ordinal[:, None] == 5))) & (bound < 20)
        ban |= (mode == 3) & (card_rank(cards) >= 9)
        blocked = (own[:, None] & new & ban)[:, actions // 12] & (actions % 12 < 6)
        draw, pile = jax.vmap(race_limits)(foe, cards, 60 - b.draw_ptr)
        risk = j.where(actions % 6 == 0, draw[:, actions // 12], pile[:, actions // 12]) < 20
        eligible = (own[:, None] & new)[:, actions // 12] & (actions % 12 < 6)
        blocked |= (
            eligible
            & risk
            & (
                (mode == 4)
                | ((mode == 5) & (ordinal[:, None] == 5))
                | ((mode == 6) & (bound[:, actions // 12] >= 20))
            )
        )
        blocked |= eligible & (mode == 7) & (ordinal[:, None] == 5) & (b.draw_ptr[:, None] >= 52)
        noise = jax.random.fold_in(key, t)
        proposal = jax.random.categorical(noise, logits)
        move = jax.random.categorical(noise, j.where(blocked, -j.inf, logits))
        if rival is None and not selfplay:
            move = j.where(own, move, op.opponent_actions(b, legal, op.BOTS.index("expert4")))
        after, _, _, final = jax.vmap(op.match_step_with_round)(env, move)
        end = final.done & ~env.done
        slot = move // 12
        color = cards[rows, slot] // 12
        opening = own & new[rows, slot] & (move % 12 < 6)
        foe_sum = (foe[rows, color, 3:] * j.arange(2, 11)).sum(1)
        remaining = 60 - b.draw_ptr.astype(j.int32) - (move % 6 == 0)
        required = jax.vmap(delay_needed)(foe, cards[rows, slot], remaining)
        values = j.stack(
            [
                ordinal,
                bound[rows, slot],
                card_rank(cards[rows, slot]),
                foe_sum,
                60 - b.draw_ptr,
                risk[rows, move],
                required,
                j.zeros_like(required),
            ],
            axis=1,
        )
        book = book.at[rows, color].set(j.where(opening[:, None], values, book[rows, color]))
        # A new entry starts at zero, so only later opposing pile draws count.
        book = book.at[:, :, -1].add(((actor != seats) & ~env.done & (move % 6 != 0))[:, None])
        order, limit, rank, taken, d, danger, needs, gifts = j.moveaxis(book, -1, 0)
        score = jax.vmap(op.expedition_scores)(final)[rows, seats]
        used = final.card_loc.reshape(-1, 5, 12) == (LOC_P0_BOARD + seats)[:, None, None]
        actual = (used[:, :, 3:] * j.arange(2, 11)).sum(2)
        red = score < 0
        loss = j.maximum(-score, 0)
        sure = limit < 20
        exists = order > 0
        wrong = (actual > limit) | (exists != used.any(2)) | (((actual < 20) & exists) != red)
        recovered = (danger > 0) & ~red
        wrong |= exists & (((needs > 0) != (danger > 0)) | (~red & (needs > gifts)))
        errors |= (
            (~env.done & (~legal[rows, move] | blocked[rows, move]))
            | (end & wrong.any(1))
            | (own & ((move != proposal) != blocked[rows, proposal]))
        )
        info = j.stack(
            [
                exists,
                red,
                sure,
                rank >= 9,
                taken >= 35,
                loss,
                sure * loss,
                sure & (d <= 8),
                sure & (d > 8),
                rank == 0,
                recovered * needs,
                recovered * gifts,
                recovered & (needs == gifts),
                recovered & (needs >= 2),
                danger,
                recovered,
            ],
            axis=2,
        )
        tally = j.where((end[:, None] & exists)[:, :, None], info, 0)
        total = total.at[rows[:, None], j.maximum(0, order - 1)].add(tally)
        return (
            t + 1,
            after,
            j.where(end[:, None, None], 0, book),
            total,
            changed | (own & (move != proposal)),
            errors,
        )

    n = len(rows)
    blank = j.zeros(n, bool)
    _, end, _, counts, changed, errors = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (
            0,
            initial,
            j.zeros((n, 5, 8), j.int32),
            j.zeros((n, 5, len(FIELDS)), j.int32),
            blank,
            blank,
        ),
    )
    scores = jax.vmap(op.match_score)(end)
    return (
        end.done.all() & ~errors.any(),
        scores[rows, seats] - scores[rows, 1 - seats],
        counts,
        changed,
    )


def run(config):
    modes = MODES + (("race", "race_fifth", "race_only") if config.get("race") else ())
    compare = config.get("compare", False)
    mode_ids = range(len(modes))
    if config.get("raw_only"):
        modes, mode_ids = ("raw",), (0,)
    if compare:
        modes = ("raw", "late_fifth", "race")
        mode_ids = (0, 7, 4)
    nets = {}
    for name, (path, u) in config["models"].items():
        nets[name], step = load_native(Path(path))
        assert step == u * 128
    for name, opp in config["games"]:
        rival = None if opp in (name, "v4") else nets[opp]
        stats = np.zeros((len(modes), 5, len(FIELDS)), np.int64)
        samples, changes = [], []
        for rep in range(config["reps"]):
            seed = config["seed"] + 2 * rep
            bank = op.paired_bank(seed, config["pairs"])
            key = jax.random.PRNGKey(seed + 1)
            scores, diffs = [], []
            for index, mode in enumerate(mode_ids):
                ok, x, counts, changed = jax.device_get(
                    arena(nets[name], rival, *bank, key, mode, selfplay=opp == name)
                )
                assert ok
                scores.append(x)
                diffs.append(changed)
                assert ((scores[0] == x) | changed).all()
                stats[index] += counts.sum(0)
            samples.append(scores)
            changes.append(diffs)
        raw = np.array(samples)[:, 0]
        if compare:
            assert not stats[2, :, -2].any()
            _, late, race = np.stack(samples, axis=1)
            win = 100 * ((race > 0).astype(float) - (late > 0))
            yield dict(
                name=name,
                opponent=opp,
                n=raw.size,
                late_gain=(late - raw).mean(),
                race_gain=(race - raw).mean(),
                delta=(race - late).mean(),
                half=ci(race - late),
                win_delta=win.mean(),
                win_half=ci(win),
                late_changes=np.array(changes)[:, 1].sum(),
                race_changes=np.array(changes)[:, 2].sum(),
            )
            print(name, opp, raw.size, flush=True)
            continue
        if len(modes) > 1:
            assert not stats[2, :, 2].any() and stats[1, 4, 2] == 0 and not stats[3, :, 3].any()
        if len(modes) > 4:
            assert not stats[4, :, -2].any() and stats[5, 4, -2] == 0
        for mode, label in enumerate(modes):
            x = np.array(samples)[:, mode]
            for k, line in enumerate(stats[mode], 1):
                yield dict(
                    name=name,
                    opponent=opp,
                    mode=label,
                    ordinal=k,
                    n=x.size,
                    **dict(zip(FIELDS, line, strict=True)),
                    changed=np.array(changes)[:, mode].sum(),
                    margin=x.mean(),
                    gain=(x - raw).mean(),
                    half=ci(x - raw),
                    win=100 * (x > 0).mean(),
                    win_delta=100 * ((x > 0).mean() - (raw > 0).mean()),
                )
        print(name, opp, raw.size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    records = list(run(json.loads(a.config.read_text())))
    with a.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
