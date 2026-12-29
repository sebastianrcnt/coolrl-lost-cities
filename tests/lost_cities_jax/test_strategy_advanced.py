"""Small feature fixtures to test action indexing and cohort definitions."""

import numpy as np
import pytest

from scripts.strategy_advanced import AdvancedSuite
from scripts.strategy_interventions import (
    denial_pairs,
    denial_response,
    reconstruct,
    tempo_pairs,
    tempo_response,
)


def _state(hand, top, piles=(-1,) * 5, opp=(0,) * 5, n=1):
    # Fill unused hand slots with wagers, which must not count as numbers.
    hand = sorted([*hand, *[48, 49, 50, 36, 37, 38, 24, 25][: 8 - len(hand)]])
    mask = np.zeros((8, 2, 6), dtype=bool)
    for i, card in enumerate(hand):
        color, index = divmod(card, 12)
        valid = index - 1 > top[color] if index >= 3 else top[color] == 0
        for draw, pile in enumerate([-1, *piles]):
            if draw == 0 or pile != -1:
                mask[i, 0, draw] = valid
                mask[i, 1, draw] = draw != color + 1
    return dict(
        hand=np.tile(hand, (n, 1)),
        mask=np.tile(mask.reshape(-1), (n, 1)),
        top=np.tile(top, (n, 1)),
        length=np.tile(np.asarray(top) > 0, (n, 1)).astype(int),
        opp_top=np.tile(opp, (n, 1)),
        opp_length=np.tile(np.asarray(opp) > 0, (n, 1)).astype(int),
        discard=np.tile(piles, (n, 1)),
        step=np.full(n, 30),
        round=np.full(n, 2),
        deck_remaining=np.full(n, 15),
        margin=np.zeros(n, dtype=int),
        carry=np.zeros(n, dtype=int),
        game=np.arange(n) // 2,
    )


def _evaluate(data, p):
    return {row["metric"]: row for row in AdvancedSuite(data).evaluate(p)}


def test_order_counts_positions_not_pairs_and_rejects_missing_time():
    # Two colors have a 4 and 7. Playing the 4 of color zero gives one
    # success and one other action, hence mean 1/2 across the two pairs.
    d = _state([5, 8, 17, 20], [2, 3, 0, 0, 0], n=3)
    d["deck_remaining"][:] = [8, 9, 7]
    d["top"][1, 1] = 5
    d["mask"][1, 24] = False
    rows = _evaluate(d, np.eye(96)[[0, 0, 12]])
    assert rows["order_low"] == dict(metric="order_low", n_states=2, n_games=1, value=0.75)
    assert rows["order_skip"]["value"] == 0
    assert rows["shed_dead"]["n_states"] == 1
    assert rows["deny_feed"]["value"] is None


def test_common_draw_only_and_matching_for_denial():
    # Both held fives are blocked for me. Only color 1 helps them. One
    # discard pile makes source 1 available exclusively when feeding.
    d = _state([6, 18], [6, 8, 0, 0, 0], [3, -1, -1, -1, -1], [7, 2, 0, 0, 0])
    p = np.zeros((1, 96))
    p[0, [6, 18, 19]] = [0.3, 0.2, 0.5]
    rows = _evaluate(d, p)
    assert rows["deny_safe_matched"]["value"] == pytest.approx(0.3)
    assert rows["deny_feed_matched"]["value"] == pytest.approx(0.2)
    d["hand"][0, 1] = 19
    rows = _evaluate(d, p)
    assert rows["deny_safe"]["n_states"] == 1
    assert rows["deny_safe_matched"]["n_states"] == 0
    d["opp_length"][0, 1] = 0
    d["opp_top"][0, 1] = 0
    assert _evaluate(d, p)["deny_safe"]["n_states"] == 0


def test_retrieval_excludes_spoiling_play_and_unshared_placement():
    d = _state([10, 29], [3, 9, 0, 0, 0], [8, 20, -1, -1, -1])
    p = np.zeros((1, 96))
    # Play 9 and draw 7 (spoiled), discard 9 and draw 7 of the other
    # color (no common placement), or take either after playing color 2.
    p[0, [1, 8, 13, 14]] = [0.4, 0.1, 0.3, 0.2]
    rows = _evaluate(d, p)
    assert rows["retrieve_live"]["value"] == pytest.approx(0.3)
    assert rows["retrieve_dead"]["value"] == pytest.approx(0.2)
    p = d["mask"] / d["mask"].sum(1, keepdims=True)
    rows = _evaluate(d, p)
    assert rows["retrieve_live"]["value"] == rows["retrieve_dead"]["value"]


def test_tempo_uses_total_score_and_excludes_no_choice_or_nonfinal_round():
    d = _state([10], [3, 8, 0, 0, 0], [8, 20, -1, -1, -1], n=6)
    d["deck_remaining"][:] = [2, 6, 1, 5, 5, 5]
    d["margin"][:] = -20
    d["carry"][:] = [30, 10, 30, 10, 25, 30]
    d["discard"][3, 0] = -1
    d["round"][5] = 1
    rows = _evaluate(d, np.eye(96)[[6, 2, 6, 6, 6, 6]])
    assert rows["tempo_ahead"]["n_states"] == rows["tempo_behind"]["n_states"] == 1
    assert rows["tempo_ahead"]["value"] == 1.0
    assert rows["tempo_behind"]["value"] == 0


def test_invalid_probabilities_rejected():
    d = _state([5], [8, 0, 0, 0, 0])
    suite = AdvancedSuite(d)
    for p in (np.eye(96)[[0]], np.full((1, 96), np.nan), np.zeros((1, 96)), np.ones(5)):
        with pytest.raises(ValueError, match="probabilities"):
            suite.evaluate(p)


def test_paired_tempo_matches_exact_lead_with_observed_non_tied_starters():
    d = _state([10], [3, 8, 0, 0, 0], [8, 20, -1, -1, -1], n=6)
    d["step"][:] = [0, 0, 0, 0, 40, 41]
    d["deck_remaining"][:] = [44, 44, 44, 44, 4, 3]
    d["player"] = np.array([0, 0, 1, 1, 0, 1])
    d["carry"][:] = [15, 35, 0, 35, 16, -16]
    d["margin"][:] = [0, 0, 0, 0, -25, 25]
    pairs = tempo_pairs(d, 10)
    np.testing.assert_array_equal(pairs, [[4, 35, 15, 1, 0], [5, -15, -35, 0, 1]])
    # Wrong starter for 35, then only a tie for a required zero carry.
    d["player"][1] = 1
    assert not len(tempo_pairs(d, 10))
    d["carry"][:4] = [0, 20, 0, 20]
    d["player"][1] = 0
    d["margin"][-2:] = [-10, 10]
    assert not len(tempo_pairs(d, 10))
    # The representation clips at 150, so exclude even witnessed 155.
    d["carry"][:2] = [135, 155]
    d["margin"][-2:] = [-145, 145]
    assert not len(tempo_pairs(d, 10))


def test_tempo_response_distinguishes_cancellation_and_other_action_changes():
    # Three pairs: faster, slower, different placement but still stock.
    p = np.eye(96)[[0, 1, 12, 1, 0, 24]]
    row = tempo_response(p)
    assert row["stock_ahead"] == row["stock_behind"] == pytest.approx(2 / 3)
    assert row["delta"] == 0
    assert row["abs_delta"] == pytest.approx(2 / 3)
    assert row["tv"] == 1
    with pytest.raises(ValueError):
        tempo_response(p[:3])


def test_denial_never_moves_public_hand_cards_or_breaks_ascending_order():
    d = _state([6], [9, 0, 0, 0, 0], opp=[7, 0, 0, 0, 0], n=5)
    d["loc"] = np.full((5, 60), 6, dtype=int)
    d["loc"][:, [6, 8, 10]] = [0, 2, 1]
    d["loc"][1, 5] = 5  # known opponent hand
    d["loc"][2, 7] = 2  # earlier number above the proposed new top
    d["loc"][3, 9] = 4  # only the non-crossing control is unavailable
    d["deck_remaining"][4] = 2
    np.testing.assert_array_equal(denial_pairs(d), [[0, 0, 8, 1], [3, 0, 8, 0]])


def test_rank_swap_replays_previous_discard_and_known_opponent_pickup():
    import jax
    from lost_cities_jax.match import match_reset_from, match_step
    from scripts.strategy_data import public_rows

    # P0 discards card 8. P1 picks it up and later plays it. In the first
    # variant it swaps with hidden card 5, changing the earlier hand order.
    prefix = [6, 8, 10, 12, 13, 14, 15, 16, 5, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    deck = prefix + [i for i in range(60) if i not in prefix]
    decks = np.tile(deck, (1, 3, 1))
    coins = np.zeros((1, 3), dtype=int)
    moves = np.array([18, 19, 12, 12])
    game = match_reset_from(decks[0], coins[0])

    def apply(state, a):
        after = match_step(state, a)[0]
        return after, after

    _, after = jax.lax.scan(apply, game, moves)
    history = jax.tree.map(lambda x, y: np.concatenate((x[None], y)), game, after)
    d = {k: np.asarray(v) for k, v in jax.jit(public_rows)(history)[0].items()}
    d["game"] = np.zeros(5, dtype=int)
    d["action"] = np.append(moves, 0)
    assert d["loc"][2, 8] == 5 and d["loc"][4, 8] == 2
    assert [4, 0, 8, 1] in denial_pairs(d).tolist()
    actual = reconstruct(
        d, (decks, coins), np.full(3, 4), swaps=(np.full(3, 8), np.array([5, 7, 9]))
    )
    np.testing.assert_array_equal(actual["opp_top"][:, 0], [4, 6, 8])
    np.testing.assert_array_equal(actual["margin"], [5, 3, 1])


def test_denial_compares_changes_inside_each_game():
    pairs = np.array([[0, 0, 7, 1], [1, 0, 7, 1], [2, 0, 7, 1]])
    # First two plies from the same match respond identically. The last
    # trial changes on the non-crossing move only.
    prob = np.eye(96)[[0, 0, 0, 6, 6, 0, 6, 6, 6]]
    main, subset, control = denial_response(prob, pairs, np.array([0, 0, 1]))
    assert main["delta"] == pytest.approx(2 / 3)
    assert control["delta"] == pytest.approx(1 / 3)
    assert subset["threshold_delta"] == pytest.approx(1 / 3)
    assert main["delta_se"] == pytest.approx(4 / 9)
    assert subset["threshold_se"] == pytest.approx(8 / 9)
