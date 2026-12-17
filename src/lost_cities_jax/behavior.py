"""Self-play diagnostics. Count each finished round once, including its last move."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from lost_cities_jax.engine import expedition_scores
from lost_cities_jax.types import DRAW_DECK, N_CARDS, N_COLORS, N_DRAW_SOURCES, State


class RoundSample(NamedTuple):
    ended: jax.Array
    length: jax.Array
    forced: jax.Array
    opened: jax.Array
    negative: jax.Array
    points: jax.Array


def sample_round(board: State, active: jax.Array) -> RoundSample:
    """Capture one board before rollover. Finished games cannot end again."""
    scores = expedition_scores(board)
    return RoundSample(
        active & board.done,
        board.step_count,
        board.draw_ptr < N_CARDS,
        (board.col_len > 0).sum(axis=-1),
        (scores < 0).sum(axis=-1),
        scores.sum(axis=-1),
    )


def behavior_metrics(samples: RoundSample, actions, actor_mask) -> dict:
    """Reduce over time and games. Action counts use the mover, round stats both seats."""
    ended = samples.ended
    seats = ended[..., None]
    rounds = ended.sum()
    opened = samples.opened
    all_open = seats & (opened == N_COLORS)
    expeditions = (opened * seats).sum()
    points = (samples.points * seats).sum()
    negative = (samples.negative * seats).sum()
    no_open = (seats & (opened == 0)).sum()
    forced = (ended & samples.forced).sum()
    length = (samples.length * ended).sum()
    deck_draws = ((actions % N_DRAW_SOURCES == DRAW_DECK) & actor_mask).sum()
    n = jnp.maximum(2 * rounds, 1)
    return {
        "rounds_completed": rounds,
        "round_plies": length,
        "forced_rounds": forced,
        "round_length_mean": length / jnp.maximum(rounds, 1),
        "forced_round_rate": forced / jnp.maximum(rounds, 1),
        "deck_draws": deck_draws,
        "deck_draw_rate": deck_draws / jnp.maximum(actor_mask.sum(), 1),
        "opened_histogram": jnp.stack([(seats & (opened == k)).sum() for k in range(N_COLORS + 1)]),
        "opened_expeditions": expeditions,
        "opened_mean": expeditions / n,
        "no_open_rate": no_open / n,
        "all_open_rate": all_open.sum() / n,
        "all_open_losing_boards": (all_open & (samples.points < 0)).sum(),
        "all_open_points": (all_open * samples.points).sum(),
        "negative_expeditions": negative,
        "negative_mean": negative / n,
        "expedition_points": points,
        "points_per_expedition": points / jnp.maximum(expeditions, 1),
    }
