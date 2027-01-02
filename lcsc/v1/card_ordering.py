"""LCSC v1, area 01. Replay and grade the single recorded Card Ordering example."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import engine, match
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    DRAW_DECK,
    LOC_DECK,
    LOC_P1_HAND,
    N_ACTIONS,
    N_CARDS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
)

CASE_NAME = "Ascending Order vs. Final-Turn Score Maximization"
ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs/results/scratchpad/2027-01-03-card-ordering/positions.json"
SHA256 = "cfba0cdf1d59b1b99355406fd79d195c9490f344f80fba3fc351605b5008fc00"
STOCK = np.arange(N_ACTIONS) % N_DRAW_SOURCES == DRAW_DECK
STRIDE = N_PLACE_TYPES * N_DRAW_SOURCES
RED_4, RED_9 = 5, 10  # Card IDs, not hand slots.
COLORS = ("빨강", "파랑", "초록", "노랑", "보라")


@dataclass(frozen=True)
class Case:
    label: str
    state: match.MatchState
    hand: tuple[int, ...]
    mask: np.ndarray
    gains: dict[int, int]

    @property
    def deck(self) -> int:
        return N_CARDS - int(self.state.round.draw_ptr)

    @property
    def answer(self) -> int:
        return max(self.gains, key=self.gains.get)

    def play(self, card: int) -> int:
        return self.hand.index(card) * STRIDE + DRAW_DECK

    def describe(self, action: int) -> str:
        slot, place = divmod(action, STRIDE)
        color, rank = divmod(self.hand[slot], CARDS_PER_COLOR)
        return f"{COLORS[color]} {rank - 1} {'버리기' if place else '내기'}"


@jax.jit
def _replay(deck, first, actions):
    def step(state, action):
        legal = engine.legal_action_mask(state)[action]
        return engine.step(state, action)[0], legal

    return jax.lax.scan(step, engine.reset_from_order(deck, first), actions)


@jax.jit
def _gains(board, actions):
    """Best additional points for us, for every legal stock-draw first move."""
    before = engine.board_score(board)[0]

    def final_turn(after):
        # The rival must draw stock. Their placement cannot change our hand, board or draw.
        after = engine.step(after, DISCARD * N_DRAW_SOURCES + DRAW_DECK)[0]
        moves = jnp.arange(DRAW_DECK, N_ACTIONS, N_DRAW_SOURCES)
        legal = engine.legal_action_mask(after)[moves]
        scores = jax.vmap(lambda a: engine.board_score(engine.step(after, a)[0])[0])(moves)
        return jnp.max(jnp.where(legal, scores, -jnp.inf))

    def value(action):
        after, _, done = engine.step(board, action)
        return jax.lax.cond(done, lambda s: engine.board_score(s)[0], final_turn, after) - before

    return jax.vmap(value)(actions)


def _case(label, record):
    deck, first = jnp.asarray(record["deck"]), record["first"]
    board, valid = _replay(deck, first, jnp.asarray(record["actions"]))
    if not valid.all() or int(board.to_move) != 0 or board.done:
        raise ValueError(f"{label}: invalid history or player")
    # Both examples start in round three with zero prior scores. The other decks are unused.
    state = match.match_reset_from(
        jnp.tile(deck, (match.N_ROUNDS, 1)), jnp.full(match.N_ROUNDS, first)
    )
    state = state._replace(round=board, round_idx=jnp.int32(match.N_ROUNDS - 1))
    hand = tuple(map(int, engine.current_hand_sorted(board)))
    mask = np.asarray(engine.legal_action_mask(board)) & STOCK
    actions = np.flatnonzero(mask)
    values = np.asarray(_gains(board, jnp.asarray(actions)))
    case = Case(label, state, hand, mask, dict(zip(actions.tolist(), values.astype(int).tolist())))

    # Every red card is visible and all four other expeditions end in 10.
    # No possible draw can provide a better second play.
    red = np.asarray(board.card_loc[:CARDS_PER_COLOR])
    if np.isin(red, [LOC_DECK, LOC_P1_HAND]).any() or not (board.col_top[0, 1:] == 10).all():
        raise ValueError(f"{label}: a hidden card could affect the answer")
    if case.deck != record["deck_left"] or len(actions) != 10:
        raise ValueError(f"{label}: unexpected deck or legal actions")
    if list(case.gains.values()).count(case.gains[case.answer]) != 1:
        raise ValueError(f"{label}: the best move must be unique")
    return case


def load() -> tuple[Case, Case]:
    """Use the recorded histories verbatim. No positions are sampled or generated."""
    raw = RECORD.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Card Ordering reference file changed")
    first, second = json.loads(raw)
    a, b = _case("A", first), _case("B", second)
    if (a.deck, b.deck) != (3, 1) or a.hand != b.hand or not np.array_equal(a.mask, b.mask):
        raise ValueError("Expected the same hand and moves at three and one remaining cards")
    if (a.answer, b.answer) != (a.play(RED_4), b.play(RED_9)):
        raise ValueError("Expected red 4 first in A and red 9 first in B")
    return a, b


def grade(cases, logits):
    """Take the top move among all legal deck draws, including discards."""
    if tuple(c.label for c in cases) != ("A", "B"):
        raise ValueError("Expected both Card Ordering positions in order")
    logits = np.asarray(logits, dtype=float)
    mask = np.stack([case.mask for case in cases])
    if logits.shape != mask.shape or not np.isfinite(logits[mask]).all():
        raise ValueError("Expected finite logits for every legal deck draw")
    scores = np.where(mask, logits, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    results = {}
    for case, row in zip(cases, probs, strict=True):
        choice = int(row.argmax())
        results[case.label] = dict(
            action=choice,
            move=case.describe(choice),
            correct=choice == case.answer,
            p4=float(row[case.play(RED_4)]),
            p9=float(row[case.play(RED_9)]),
        )
    return dict(choices=results, both=all(r["correct"] for r in results.values()))


def score(cases, checkpoint: Path):
    actor, _ = load_native(checkpoint)
    state = jax.tree.map(lambda *xs: jnp.stack(xs), *(c.state for c in cases))
    who = state.round.to_move.astype(jnp.int32)
    obs = jax.vmap(match_observation)(state, who)
    mask = jnp.stack([c.mask for c in cases])
    return grade(cases, policy_logits(actor, obs, mask, state=state, who=who))
