"""Behavioral probes of policy probabilities on public decision positions.

Each pair compares two options in *the same state* with a common set of legal
completions. Sum policy mass over those completions, average over eligible
pairs in each state, then average states. Other actions contribute zero. This
keeps a policy indifferent to both options from looking decisive. Uniform
legal play has equal mass on both sides, even with unavailable draws.

Tempo includes a between-state comparison and a separate, paired experiment
on the prior score. Running this module writes the paired results as a CSV.
All results are descriptive.
The opportunity to play a card does not prove that taking or denying it is
profitable. Ranks, locations, other choices, and even the number of turns in
each game vary. States in one game are correlated. V4-generated positions
are not an estimate of the distribution during a model's own games.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rank(card):
    """Numeric value, with wagers and empty piles both encoded as zero."""
    return np.where((card >= 0) & (card % 12 >= 3), card % 12 - 1, 0)


def _late(data):
    # There must be an alternative to stock after *every* placement.
    # One discard can block at most one nonempty pile.
    deck = data["deck_remaining"]
    return (
        (data["round"] == 2)
        & (deck >= 2)
        & (deck <= 6)
        & (data["step"] < 399)
        & ((data["discard"] >= 0).sum(1) >= 2)
    )


@dataclass
class _Probe:
    state: np.ndarray
    action: np.ndarray
    weight: np.ndarray
    n_states: int
    n_games: int

    def measure(self, name, prob):
        value = None
        if self.n_states:
            mass = prob[self.state, self.action] * self.weight
            value = float(mass.sum(dtype=np.float64) / self.n_states)
        return dict(metric=name, n_states=self.n_states, n_games=self.n_games, value=value)


class AdvancedSuite:
    """Compile sparse action indices once, then reuse them for each policy."""

    def __init__(self, data):
        self.game = data["game"]
        self.mask = np.asarray(data["mask"], dtype=bool)
        if self.mask.shape != (len(self.game), 96) or not self.mask.any(1).all():
            raise ValueError("Each position needs a 96-action mask with a legal move")
        self.probes = {}
        hand = data["hand"]
        rank, color = _rank(hand), hand // 12
        piles, top, length = data["discard"], data["top"], data["length"]
        deck, step = data["deck_remaining"], data["step"]
        room = (deck >= 3) & (step <= 396)
        early = room & (deck >= 8)
        mine = np.take_along_axis(top, color, 1)
        theirs = np.take_along_axis(data["opp_top"], color, 1)
        active = np.take_along_axis(length, color, 1) > 0
        playable = active & (rank > mine)
        dead = (rank > 0) & (rank < mine)
        same = color[:, :, None] == color[:, None, :]

        # Two legal numbers on the same expedition. Higher first strands the lower.
        candidates = same & playable[:, None, :]
        low = playable & (candidates.sum(2) == 2) & early[:, None]
        order = low[:, :, None] & candidates & (rank[:, :, None] < rank[:, None, :])
        self._hand_pair(("order_low", "order_skip"), order, play=True)

        # Both discards have the same draw menu. Opponent usefulness can differ.
        shed = (dead & early[:, None])[:, :, None] & candidates
        self._hand_pair(("shed_dead", "shed_live"), shed)

        # I cannot play either number. Only one fits an existing opponent column.
        # Exact rank matching reduces the confound of preferring low discards.
        both_open = np.take_along_axis(data["opp_length"], color, 1) > 0
        blocked = dead & both_open & room[:, None]
        safe, feed = blocked & (rank < theirs), blocked & (rank > theirs)
        deny = safe[:, :, None] & feed[:, None, :]
        self._hand_pair(("deny_safe", "deny_feed"), deny)
        matched = deny & (rank[:, :, None] == rank[:, None, :])
        self._hand_pair(("deny_safe_matched", "deny_feed_matched"), matched)

        # Pair numeric pile tops on open expeditions. A legal placement may
        # itself raise my top, stranding the live draw. Exclude that placement
        # on *both* sides, as well as discarding onto either selected pile.
        value = _rank(piles)
        live = (length > 0) & (value > top) & room[:, None]
        stale = (value > 0) & (value < top)
        row, good, bad = np.nonzero(live[:, :, None] & stale[:, None, :])
        placement = np.arange(16)
        slot = placement // 2
        spoils = (
            (placement % 2 == 0)
            & (color[row][:, slot] == good[:, None])
            & (rank[row][:, slot] >= value[row, good, None])
        )
        a = 6 * placement + good[:, None] + 1
        b = 6 * placement + bad[:, None] + 1
        self._pair(("retrieve_live", "retrieve_dead"), row, a, b, ~spoils)

        # Both carry and current round margin are mover minus opponent.
        lead = data["carry"].astype(np.int32) + data["margin"]
        late = _late(data)
        for name, side in (("tempo_ahead", lead >= 10), ("tempo_behind", lead <= -10)):
            rows = np.flatnonzero(late & side)
            pair, place = np.nonzero(self.mask[rows, ::6])
            self._save(name, rows[pair], place * 6, np.ones(len(pair)))

    def _hand_pair(self, names, pairs, play=False):
        row, i, j = np.nonzero(pairs)
        draw = np.arange(6) + (0 if play else 6)
        self._pair(names, row, 12 * i[:, None] + draw, 12 * j[:, None] + draw)

    def _pair(self, names, row, a, b, allowed=True):
        common = self.mask[row[:, None], a] & self.mask[row[:, None], b] & allowed
        counts = np.bincount(row[common.any(1)], minlength=len(self.game))
        pair, move = np.nonzero(common)
        state = row[pair]
        weight = 1.0 / counts[state]
        for name, actions in zip(names, (a, b), strict=True):
            self._save(name, state, actions[pair, move], weight)

    def _save(self, name, state, actions, weight):
        unique = np.unique(state)
        self.probes[name] = _Probe(
            state, actions, weight, len(unique), len(np.unique(self.game[unique]))
        )

    def evaluate(self, prob):
        """Return one row per metric. Empty cohorts have value None, not zero."""
        prob = np.asarray(prob)
        if (
            prob.shape != self.mask.shape
            or not np.isfinite(prob).all()
            or (prob < 0).any()
            or not np.allclose(prob.sum(1), 1, atol=1e-6)
            or np.any(prob[~self.mask])
        ):
            raise ValueError("Expected normalized probabilities supported on legal actions")
        return [probe.measure(name, prob) for name, probe in self.probes.items()]


if __name__ == "__main__":
    import jax
    from scripts.strategy_data import LAMBDAS, UPDATES
    from scripts.strategy_interventions import paired_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/strategy-d"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--denial-output", type=Path)
    parser.add_argument("--lambdas", type=int, nargs="+", choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--updates", type=int, nargs="+", choices=UPDATES, default=UPDATES)
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    paired_report(args.root, args.output, args.lambdas, args.updates, args.denial_output)
