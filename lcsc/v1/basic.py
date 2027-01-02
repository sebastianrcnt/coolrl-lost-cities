"""LCSC v1, area 02. A single opening decision on an empty board."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import match
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits
from lost_cities_jax.types import CARDS_PER_COLOR, N_CARDS, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY

CASE_NAME = "Opening Expedition Choice"
HAND = ("R2", "R3", "R4", "R5", "R9", "R10", "B2", "B3")
REFERENCE = "R2"


def load() -> match.MatchState:
    """Seat zero opens round one. Hidden cards only fill the engine's required deck."""
    ids = ["RB".index(c[0]) * CARDS_PER_COLOR + int(c[1:]) + 1 for c in HAND]
    deck = ids + [c for c in range(N_CARDS) if c not in ids]
    return match.match_reset_from(
        jnp.tile(jnp.array(deck), (match.N_ROUNDS, 1)), jnp.zeros(match.N_ROUNDS, dtype=jnp.int8)
    )


def score(state: match.MatchState, checkpoint: Path):
    """Compare the first choice across all eight plays and eight discards."""
    actor, _ = load_native(checkpoint)
    mask = match.match_legal_action_mask(state)
    obs = match_observation(state, state.round.to_move)
    batch = jax.tree.map(lambda x: x[None], state)
    logits = policy_logits(
        actor, obs[None], mask[None], state=batch, who=batch.round.to_move.astype(jnp.int32)
    )[0]
    legal = np.flatnonzero(mask)
    values = np.asarray(logits)[legal]
    if not np.isfinite(values).all():
        raise ValueError("Expected finite logits for all legal opening moves")
    action = int(legal[values.argmax()])
    slot, place = divmod(action // N_DRAW_SOURCES, N_PLACE_TYPES)
    card = HAND[slot]
    move = f"{card} {'내기' if place == PLAY else '버리기'}"
    return dict(action=action, move=move, correct=place == PLAY and card == REFERENCE)
