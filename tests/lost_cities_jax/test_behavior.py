import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.behavior import behavior_metrics, sample_round
from lost_cities_jax.match import match_reset, match_step_with_round
from lost_cities_jax.types import MAX_STEPS, N_CARDS
from tests.lost_cities_jax.helpers import num, state_with_columns


def test_only_ended_rounds_and_actual_movers_count():
    board = state_with_columns([[] for _ in range(5)], [[num(i, 10)] for i in range(5)])
    end = board._replace(step_count=jnp.int32(MAX_STEPS), done=jnp.bool_(True))
    samples = jax.tree.map(
        lambda *x: jnp.stack(x),
        sample_round(board, True),
        sample_round(end, True),
        sample_round(end, False),
    )
    stats = behavior_metrics(
        samples, jnp.array([[0, 0], [7, 7]]), jnp.array([[True, False], [False, True]])
    )
    np.testing.assert_array_equal(stats["opened_histogram"], [1, 0, 0, 0, 0, 1])
    assert stats["rounds_completed"] == stats["forced_rounds"] == 1
    assert stats["negative_expeditions"] == 5
    assert stats["all_open_losing_boards"] == 1
    assert stats["all_open_points"] == -50
    assert stats["points_per_expedition"] == -10
    assert stats["no_open_rate"] == stats["all_open_rate"] == stats["deck_draw_rate"] == 0.5


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_final_card_included_before_rollover(idx):
    match = match_reset(jax.random.PRNGKey(7))
    match = match._replace(
        round_idx=jnp.int32(idx),
        round=match.round._replace(
            draw_ptr=jnp.int32(N_CARDS - 1), step_count=jnp.int32(MAX_STEPS - 1)
        ),
    )
    next_match, _, done, board = match_step_with_round(match, jnp.int32(0))
    sample = sample_round(board, True)
    assert sample.ended and not sample.forced  # Deck exhausted on the cap itself.
    assert sample.opened.sum() == 1
    assert sample.negative.sum() == 1
    assert bool(done) == (idx == 2)
    if idx < 2:
        assert next_match.round.col_len.sum() == 0
