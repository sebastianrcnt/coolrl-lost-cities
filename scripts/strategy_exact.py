"""Score decisions on a fixed bank of *pre-action* classic Lost Cities views.

Only the final round has no next-round initiative to consider. In the first
two rounds, round_end measures points on this board only. All losses are in
score-difference units, not wins, and ties between maxima incur zero loss.

final_end scores actions that finish the match. Drawing the last deck card
is optional when a discard can be taken. The 400th ply always ends the round.

final_one_guarantee scores every action with one deck card in the final round.
The best immediate gain M is guaranteed by drawing the deck. On a pile draw
with gain G, the opponent can end for their best immediate gain B >= 0, so
the maximin shortfall is at least M-G+B. We use a public lower bound on B.
This need not be a mistake against a particular opponent.

final_two_stock compares only deck draws at two cards in the final round.
After any such placement the opponent's hand and board are unchanged. They
can stop for B. Delaying earns them at most B and lets us stop for >= 0.
Thus value relative to the current margin is G-B under best responses, and
the gap within deck draws is exactly M-G even without seeing their hand.
See formal/LostCities/{Security,TwoStock}.lean for the related rules.
"""

import numpy as np


def _play_gain(length, wagers, rank):
    """Increment for *legal* plays. The eighth-card bonus is not multiplied."""
    opened = length > 0
    return np.where(
        rank == 0,
        np.where(opened, -20, -40),
        rank * (1 + wagers) + 20 * (length == 7) - 20 * ~opened,
    )


def _reply_floor(data, rows):
    """At one deck card, at most one unknown card is outside the opponent hand."""
    color, slot = np.divmod(np.arange(60), 12)
    rank = np.where(slot < 3, 0, slot - 1)
    length = data["opp_length"][rows][:, color]
    wagers = data["opp_wagers"][rows][:, color]
    # No wager or new expedition beats discarding for zero on the last move.
    legal = rank > data["opp_top"][rows][:, color]
    gain = np.maximum(0, np.where(legal, _play_gain(length, wagers, rank), 0))
    loc = data["loc"][rows]
    known = np.where(loc == 5, gain, 0).max(axis=1)
    unknown = np.where(loc == 6, gain, 0)
    return np.maximum(known, np.partition(unknown, -2, axis=1)[:, -2])


def _summary(name, games, prob, legal, scored, gap):
    """Position means. Conditional metrics divide pooled totals by scored mass."""
    n = len(prob)
    result = dict(test=name, positions=n, games=len(np.unique(games)))
    err = scored & (gap > 0)
    loss = np.where(scored, gap, 0)
    greedy = (np.arange(n), prob.argmax(axis=1))
    mass = float((scored * prob).sum())
    miss = float((err * prob).sum())
    points = float((loss * prob).sum())
    result.update(
        scored_mass=mass / n if n else None,
        mistake_mass=miss / n if n else None,
        points_lost=points / n if n else None,
        conditional_mistake=miss / mass if mass else None,
        conditional_points=points / mass if mass else None,
        top1_scored=float(scored[greedy].mean()) if n else None,
        top1_mistake=float(err[greedy].mean()) if n else None,
        top1_points=float(loss[greedy].mean()) if n else None,
        uniform_points=float((loss.sum(1) / legal.sum(1)).mean()) if n else None,
    )
    return result


def evaluate(data, probs):
    """Return rows of diagnostic metrics for a strategy_data bank and one policy.

    Per-position unconditional metrics assign zero charge to unscored actions,
    not credit for a correct answer. Report scored_mass alongside those values.
    Top-1 breaks ties by lowest action ID. uniform_points samples legal actions.
    Subgroups overlap and should not be summed. Empty denominators yield None.
    """
    if probs.shape != data["mask"].shape or probs.shape[1:] != (96,):
        raise ValueError("Expected one 96-action distribution per view")
    rows = (data["deck_remaining"] <= 2) | (data["step"] == 399)
    prob = np.asarray(probs[rows], dtype=np.float64)
    legal = data["mask"][rows].astype(bool)
    if (prob < 0).any() or prob[~legal].any() or not np.allclose(prob.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid endgame policy distribution")
    game = data["game"][rows]
    final = data["round"][rows] == 2
    last = data["deck_remaining"][rows] == 1
    cap = data["step"][rows] == 399
    ends = legal & (cap[:, None] | (last[:, None] & (np.arange(96) % 6 == 0)))
    colors, slot = np.divmod(data["hand"][rows].astype(int), 12)
    rank = np.where(slot < 3, 0, slot - 1)
    length = np.take_along_axis(data["length"][rows], colors, axis=1)
    wagers = np.take_along_axis(data["wagers"][rows], colors, axis=1)
    gain = np.where(legal[:, ::12], _play_gain(length, wagers, rank), -100)
    best = np.maximum(gain.max(axis=1), 0)
    # 8 hand slots × (play, discard) × 6 draws. A stock draw is always legal
    # after any legal placement. The gain ignores the draw source.
    actions = np.arange(96)
    play = actions % 12 < 6
    delta = np.where(play, gain[:, actions // 12], 0)
    gap = best[:, None] - delta
    result = []

    def add(test, subset, scored=ends, loss=gap):
        result.append(
            _summary(test, game[subset], prob[subset], legal[subset], scored[subset], loss[subset])
        )

    finish = final & (last | cap)
    add("round_end", last | cap)
    add("final_end", finish)
    add("final_end_forced", finish & (ends == legal).all(1))
    add("final_end_discard_best", finish & (best == 0))
    add("final_end_profit_available", finish & (best > 0))
    margin = data["carry"][rows] + data["margin"][rows]
    nonwinning = ends & (margin[:, None] + delta <= 0)
    stakes = finish & (margin + best > 0) & nonwinning.any(1)
    add("final_end_win_at_stake", stakes)
    add("final_end_missed_win", stakes, nonwinning)

    # Strict reversals. Even a lucky tie-break using the simplified score
    # would not be optimal under the real rules.
    for name, ignored in [
        ("multiplier", wagers * rank),
        ("bonus", 20 * (length == 7)),
    ]:
        naive = gain - ignored
        reversal = naive.max(1) > np.where(gain == best[:, None], naive, -100).max(1)
        add("final_end_" + name, finish & (best > 0) & reversal)

    # Which errors did the model actually make? A new wager is charged
    # under opening, not repeat_wager. A discard only costs a missed gain.
    for name, choices in [
        ("opening", play & (length[:, actions // 12] == 0)),
        ("repeat_wager", play & (length[:, actions // 12] > 0) & (rank[:, actions // 12] == 0)),
        ("discard", ~play),
    ]:
        opportunities = ends & choices
        add("final_end_" + name, finish & opportunities.any(1), opportunities)

    # Conditional on playing an existing expedition with multiple legal
    # numeric choices, how much is lost by not playing its largest number?
    eligible = gain > 0
    same = (colors[:, :, None] == colors[:, None, :]) & eligible[:, None, :]
    comparable = eligible & (same.sum(2) >= 2)
    color_best = np.where(same, gain[:, None, :], 0).max(2)
    rank_choices = ends & play & comparable[:, actions // 12]
    add(
        "final_end_rank",
        finish & comparable.any(1),
        rank_choices,
        (color_best - gain)[:, actions // 12],
    )

    # Charge a pile draw for the gain the opponent can guarantee by stopping.
    floor = _reply_floor(data, rows)
    add("final_one_guarantee", final & last, legal, gap + (~ends * floor[:, None]))
    add("final_two_stock", final & ~last & ~cap, legal & (actions % 6 == 0))
    return result
