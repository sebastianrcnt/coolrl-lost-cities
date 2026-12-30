import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.engine import board_score, legal_action_mask, step
from lost_cities_jax.types import LOC_P0_HAND
from scripts.strategy_exact import _reply_floor, evaluate
from scripts.strategy_fixtures import bank, score
from tests.lost_cities_jax.helpers import hs, num, state_with_columns


def position():
    # Deliberately include a blocked card, the maximum eighth-card bonus,
    # an extra investment, an opening number, a first wager and a pile draw.
    b = state_with_columns(
        [
            [hs(0), hs(0, 1), hs(0, 2), *[num(0, i) for i in range(2, 6)]],
            [hs(1)],
            [],
            [],
            [num(4, 9)],
        ]
    )
    hand = np.array(
        [num(0, 8), num(0, 10), hs(1, 1), num(1, 4), num(2, 7), hs(3), num(4, 2), num(4, 10)]
    )
    b = b._replace(
        card_loc=b.card_loc.at[hand].set(LOC_P0_HAND),
        draw_ptr=jnp.int32(59),
        deck_order=b.deck_order.at[59].set(num(2, 8)),
        pile_len=b.pile_len.at[2].set(1),
        pile=b.pile.at[2, 0].set(num(2, 9)),
    )
    data = dict(
        length=b.col_len[0],
        wagers=b.col_hs[0],
        hand=hand,
        mask=legal_action_mask(b),
        step=43,
        carry=0,
        margin=0,
        game=0,
        round=2,
        deck_remaining=1,
        loc=np.zeros(60),
        opp_length=b.col_len[1],
        opp_top=b.col_top[1],
        opp_wagers=b.col_hs[1],
    )
    return b, {k: np.array(v)[None] for k, v in data.items()}


def report(data, action):
    return {row["test"]: row for row in evaluate(data, np.eye(96)[[action]])}


def test_all_terminal_gaps_against_independent_jax_step():
    b, data = position()
    # At the cap even taking from a discard pile ends the game.
    b = b._replace(step_count=jnp.int32(399))
    data["step"][:] = 399
    legal = np.flatnonzero(data["mask"][0])
    after, _, done = jax.vmap(step, in_axes=(None, 0))(b, legal)
    scores = np.asarray(jax.vmap(board_score)(after)[:, 0] - board_score(b)[0])
    assert done.all() and scores.max() == 60 and scores.min() == -40
    for a, gain in zip(legal, scores, strict=True):
        out = report(data, a)
        assert out["final_end_forced"]["scored_mass"] == 1
        assert out["final_end"]["points_lost"] == 60 - gain
        assert out["final_one_guarantee"]["points_lost"] == 60 - gain
    # Smaller of two numbers in the same expedition loses 2 × 4.
    assert report(data, 0)["final_end_rank"]["points_lost"] == 8
    with pytest.raises(ValueError, match="distribution"):
        report(data, 72)  # playing 2 on a 9


def test_optional_pickup_and_scoring_denominators():
    _, data = position()
    prob = np.zeros((1, 96))
    prob[0, [0, 12, 15]] = [0.125, 0.375, 0.5]
    out = {row["test"]: row for row in evaluate(data, prob)}
    end = out["final_end"]
    assert end["scored_mass"] == 0.5
    assert end["points_lost"] == 1
    assert end["conditional_points"] == 2
    assert end["conditional_mistake"] == 0.25
    assert end["top1_scored"] == 0
    assert out["final_end_forced"]["positions"] == 0
    assert report(data, 15)["final_end"]["conditional_mistake"] is None
    data["deck_remaining"][:] = 2
    out = report(data, 24)
    assert out["final_end"]["positions"] == 0
    assert out["final_two_stock"]["points_lost"] == 80
    assert report(data, 15)["final_two_stock"]["scored_mass"] == 0
    data["step"][:] = 399
    assert report(data, 15)["final_two_stock"]["positions"] == 0
    data["round"][:] = 1
    assert report(data, 0)["round_end"]["points_lost"] == 8
    assert report(data, 0)["final_end"]["positions"] == 0


def test_reply_floor_when_one_unknown_card_is_the_stock():
    _, data = position()
    data["opp_length"][0, 3] = 1
    data["opp_top"][0, 3] = 2
    data["loc"][0, num(3, 7)] = 5
    data["loc"][0, num(3, 10)] = 6
    assert _reply_floor(data, np.array([True]))[0] == 7
    data["loc"][0, num(3, 9)] = 6
    # Even if 10 is the last stock card, 9 is available to the opponent.
    assert report(data, 15)["final_one_guarantee"]["points_lost"] == 9
    # Playing the same card and actually ending denies the reply.
    assert report(data, 12)["final_one_guarantee"]["points_lost"] == 0


def test_missed_win_counts_ties_uses_carry_and_excludes_continuations():
    _, data = position()
    data["carry"][:] = -55
    data["margin"][:] = 3
    # A draw with +52 instead of a win with +60. The other half of the
    # distribution either wins immediately or declines to end.
    prob = np.zeros((1, 96))
    prob[0, [0, 12, 15]] = [0.5, 0.25, 0.25]
    metrics = {row["test"]: row for row in evaluate(data, prob)}
    assert metrics["final_end_win_at_stake"]["scored_mass"] == 0.75
    assert metrics["final_end_missed_win"]["scored_mass"] == 0.5
    data["margin"][:] = -5
    assert report(data, 0)["final_end_win_at_stake"]["positions"] == 0


@pytest.mark.parametrize("controls,templates", [(False, 8), (True, 12)])
def test_reachable_fixtures_and_reference_controls(controls, templates):
    data = bank(variants=1, bonus_controls=controls)
    assert len(data["hand"]) == templates * 20
    v4 = list(score(data, np.eye(96)[data["action"]], "v4"))
    assert all(row["p_best_end"] == 1 for row in v4)
    assert all(row["both_top1_among_ends"] == 1 for row in v4 if row["template"].endswith("_on"))
    uniform = data["mask"] / data["mask"].sum(1, keepdims=True)
    rows = list(score(data, uniform, "uniform"))
    assert all(row["paired_target_shift"] == 0 for row in rows if row["template"].endswith("_on"))
    assert all(row["loss_given_end"] > 0 for row in rows)
    # FP32 rounding can zero out all deck draws. Preserve the original
    # end mass while using a separate ending-only policy for the exercise.
    piles = data["mask"] & (np.arange(96) % 6 != 0)
    pile_prob = piles / piles.sum(1, keepdims=True)
    with pytest.raises(ValueError, match="ending-only"):
        list(score(data, pile_prob, "test"))
    rows = list(score(data, pile_prob, "test", np.eye(96)[data["action"]]))
    assert all(row["zero_end_rows"] == 20 for row in rows)
    for row in rows:
        if row["template"].endswith("_on"):
            assert row["both_top1_among_ends"] == 1
            assert row["both_top1_correct"] == 0
