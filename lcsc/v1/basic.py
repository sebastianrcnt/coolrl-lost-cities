"""LCSC v1, area 02. Four independent early-game decisions."""

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import engine, match
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits
from lost_cities_jax.types import CARDS_PER_COLOR, N_CARDS, N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


@dataclass(frozen=True)
class Case:
    name: str
    hand: tuple[str, ...]
    reference: str
    red_only: bool = False
    red_open: bool = False


CASES = (
    Case("Opening Expedition Choice", ("R2", "R3", "R4", "R5", "R9", "R10", "B2", "B3"), "R2"),
    Case(
        "Avoiding a Large Skip",
        ("R4", "R9", "B2", "B6", "G3", "G8", "Y4", "P7"),
        "R4",
        red_only=True,
        red_open=True,
    ),
    Case(
        "Wager Before Numbers",
        ("RW", "R7", "R8", "R9", "B2", "B6", "G3", "G8"),
        "RW",
        red_only=True,
    ),
    Case(
        "Consecutive Card Order",
        ("R4", "R5", "B2", "B6", "G3", "G8", "Y4", "P7"),
        "R4",
        red_only=True,
        red_open=True,
    ),
)


def _card_id(card: str) -> int:
    rank = 0 if card[1:] == "W" else int(card[1:]) + 1
    return "RBGYP".index(card[0]) * CARDS_PER_COLOR + rank


def load(case: Case = CASES[0]) -> match.MatchState:
    """Replay R3 and the opponent's B3 for the two already-open expeditions."""
    prefix = case.hand
    if case.red_open:
        # P7 replaces R3 on the first draw. Both players play their lowest slot.
        opponent = ("B3", "B5", "B8", "G2", "G7", "Y5", "Y9", "P8")
        prefix = ("R3", *case.hand[:-1], *opponent, case.hand[-1])
    ids = [_card_id(card) for card in prefix]
    deck = ids + [c for c in range(N_CARDS) if c not in ids]
    state = match.match_reset_from(
        jnp.tile(jnp.array(deck), (match.N_ROUNDS, 1)), jnp.zeros(match.N_ROUNDS, dtype=jnp.int8)
    )
    if case.red_open:
        for _ in range(2):
            state = match.match_step(state, 0)[0]
    if tuple(map(int, engine.current_hand_sorted(state.round))) != tuple(map(_card_id, case.hand)):
        raise ValueError(f"Unexpected hand for {case.name}")
    return state


def grade(case: Case, mask, logits):
    """Restrict only the three ordering questions to plays on the red expedition."""
    legal = np.flatnonzero(mask)
    if case.red_only:
        slots, places = np.divmod(legal // N_DRAW_SOURCES, N_PLACE_TYPES)
        red = np.array([card.startswith("R") for card in case.hand])
        legal = legal[(places == PLAY) & red[slots]]
    values = np.asarray(logits)[legal]
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid choices for {case.name}")
    if np.count_nonzero(values == values.max()) > 1:
        return dict(action=None, move="공동 1위", correct=False)
    action = int(legal[values.argmax()])
    slot, place = divmod(action // N_DRAW_SOURCES, N_PLACE_TYPES)
    card = case.hand[slot]
    move = f"{card} {'내기' if place == PLAY else '버리기'}"
    return dict(action=action, move=move, correct=place == PLAY and card == case.reference)


def score_all(states, checkpoint: Path, cases=CASES):
    """Obtain the full policy once per checkpoint, then grade each question separately."""
    actor, _ = load_native(checkpoint)
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    who = batch.round.to_move.astype(jnp.int32)
    masks = jax.vmap(match.match_legal_action_mask)(batch)
    obs = jax.vmap(match_observation)(batch, who)
    logits = policy_logits(actor, obs, masks, state=batch, who=who)
    return [grade(case, m, row) for case, m, row in zip(cases, masks, logits, strict=True)]


def score(state: match.MatchState, checkpoint: Path, case: Case = CASES[0]):
    """Score one position, defaulting to the original opening question."""
    return score_all([state], checkpoint, cases=(case,))[0]
