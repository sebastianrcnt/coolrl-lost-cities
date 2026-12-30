"""Evaluate the 426-input D sweep on the same paired deals as gae_investment."""

import csv
import hashlib
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.match import N_ROUNDS
from lost_cities_jax.native import load_native

LAMBDAS = (50, 60, 70, 80, 90, 97)
UPDATES = (250, 500, 750, 1000)
DEALS = 512


@jax.jit(static_argnames=("opponent", "record"))
def play(net, initial, seats, key, opponent, record=False, *, other=None):
    """Accumulate PPO stats from each finished board before the next deal."""
    idx = jnp.arange(len(seats))

    def step(carry):
        t, env, total, invalid, moves = carry
        live = ~env.done
        who = env.round.to_move.astype(jnp.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, who)
        logits = op.policy_logits(net, obs, mask, state=env, who=who)
        rival = live & (who != seats)
        if opponent == "direct":
            if other is None:
                raise ValueError("Direct play requires a second policy")
            alt = op.policy_logits(other, obs, mask, state=env, who=who)
            logits = jnp.where(rival[:, None], alt, logits)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if opponent == "v4":
            move = jnp.where(rival, jax.vmap(op.expert_v4_action)(env.round), move)
        elif opponent == "v5":
            move = jnp.where(rival, op.search_actions(env.round, rival), move)
        elif opponent != "direct":
            raise ValueError(opponent)
        invalid |= jnp.any(live & ~mask[idx, move])
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, move)
        end = live & board.done
        length = board.col_len[idx, seats]
        wagers = board.col_hs[idx, seats]
        points = jax.vmap(op.expedition_scores)(board)[idx, seats]
        opened = (length > 0).sum(1)
        fields = jnp.stack(
            [
                board.done,
                opened,
                opened == 5,
                (points < 0).sum(1),
                (length >= 8).any(1),
                (length >= 8).sum(1),
                (wagers > 0).any(1),
                wagers.sum(1),
                (wagers > 0).sum(1),
                ((wagers > 0) & (points < 0)).sum(1),
                points.sum(1),
                board.draw_ptr < op.N_CARDS,
            ],
            axis=1,
        )
        if record:
            moves = moves.at[t].set(jnp.where(live, move, -1).astype(jnp.int8))
        return t + 1, after, total + end[:, None] * fields.astype(jnp.int32), invalid, moves

    moves = jnp.empty((op.MATCH_SCAN_STEPS, len(seats)), jnp.int8) if record else None
    t, final, totals, invalid, moves = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, jnp.zeros((len(seats), 12), jnp.int32), jnp.array(False), moves),
    )
    score = jax.vmap(op.match_score)(final)
    valid = final.done.all() & ~invalid & (totals[:, 10] == score[idx, seats]).all()
    result = valid, totals, score[idx, seats] - score[idx, 1 - seats]
    return (*result, moves, t) if record else result


def summarize(totals, margin):
    """Rate denominators are matches, player-rounds or expeditions as indicated."""
    if totals.shape != (len(margin), 12) or len(margin) % 2:
        raise ValueError("Expected paired three-round totals")
    rounds, opens, five, red, hit, bonuses, bet, cards, invested, bad_bets, _, forced = totals.T
    if not (
        np.all(rounds == N_ROUNDS)
        and np.all(five * 5 <= opens)
        and np.all(red <= opens)
        and np.all((hit <= bonuses) & (bonuses <= opens))
        and np.all((bet <= invested) & (invested <= opens))
        and np.all((invested <= cards) & (cards <= 3 * invested))
        and np.all(bad_bets <= np.minimum(red, invested))
    ):
        raise ValueError("Inconsistent three-round totals")
    won = margin > 0
    win, win_half = op.paired_estimate(won)
    gap, gap_half = op.paired_estimate(margin)
    n = rounds.sum()
    return {
        "games": len(margin),
        "wins": won.sum(),
        "draws": (margin == 0).sum(),
        "losses": (margin < 0).sum(),
        "win": win,
        "win_half95": win_half,
        "margin": gap,
        "margin_half95": gap_half,
        "opens": opens.sum() / n,
        "all_five": five.sum() / n,
        "negative_share": red.sum() / opens.sum() if opens.sum() else None,
        "bonus_round": hit.sum() / n,
        "bonuses": bonuses.sum() / n,
        "wager_round": bet.sum() / n,
        "wager_cards": cards.sum() / n,
        "wager_expeditions": invested.sum() / n,
        "wager_negative_share": bad_bets.sum() / invested.sum() if invested.sum() else None,
        "forced_rounds": forced.sum(),
    }


def checkpoint(folder, lam, update, seed=0, *, final_update=1000):
    line = (folder / "config.log").read_text().splitlines()[0]
    fields = dict(x.split("=") for x in line.split())
    settings = [float(fields[k]) for k in ("gae_lambda", "learning_rate", "entropy_coef")]
    if int(fields["seed"]) != seed or not np.allclose(settings, [lam / 100, 0.0003, 0.01]):
        raise ValueError(folder)
    path = folder / ("state.bin" if update == final_update else f"state.bin.update{update}")
    raw = path.read_bytes()
    net, step = load_native(path)
    if (
        raw[:8] != b"LCPPO00P"
        or int.from_bytes(raw[32:36], "little") != seed
        or not isinstance(net, MinimalActor)
        or step != 128 * update
    ):
        raise ValueError(path)
    return net, hashlib.sha256(raw).hexdigest()


def main(root, seed=0):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    out = root / "arena"
    out.mkdir(exist_ok=True)
    with (out / "matches.csv.tmp").open("w") as stream:
        writer = None
        for opponent in ("v4", "v5"):
            for update in UPDATES:
                for lam in LAMBDAS:
                    net, digest = checkpoint(root / f"d{lam}", lam, update, seed)
                    valid, totals, margin = jax.device_get(play(net, *bank, key, opponent))
                    if not valid or margin.shape != (2 * DEALS,):
                        raise ValueError((opponent, update, lam))
                    result = summarize(totals, margin)
                    np.savez(out / f"{opponent}-{update}-{lam}.npz", totals=totals, margin=margin)
                    row = {
                        "model": "D",
                        "lambda": f"{lam / 100:.2f}",
                        "update": update,
                        "opponent": opponent,
                        **result,
                        "sha": digest,
                    }
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(
                        f"{opponent} PPO{update} λ={lam / 100:.2f} win={result['win']:.2%} "
                        f"margin={result['margin']:+.2f} opens={result['opens']:.3f}"
                    )
    (out / "matches.csv.tmp").replace(out / "matches.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
