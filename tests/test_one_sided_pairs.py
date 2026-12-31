import json

import numpy as np
import pytest

from scripts import one_sided_pairs as osp


@pytest.fixture(scope="module")
def cases():
    """Hand-built matched boards. Color 0 holds the target, color 1 the alternative."""
    hand = {
        "open": [8, 23, 24, 25, 36, 37, 48, 49],
        "multiplier": [6, 20, 24, 25, 36, 37, 48, 49],
        "bonus": [10, 23, 24, 25, 36, 37, 48, 49],
        "bonus20": [10, 23, 24, 25, 36, 37, 48, 49],
        "bonus27": [10, 22, 24, 25, 36, 37, 48, 49],
    }
    # (off, on) cards on color 0, cards on color 1, wagers per color.
    board = {
        "open": ((0, 1), 0, ((0, 0), (0, 0))),
        "multiplier": ((1, 2), 1, ((0, 0), (1, 0))),
        "bonus": ((6, 7), 1, ((0, 0), (0, 0))),
        "bonus20": ((6, 7), 2, ((0, 1), (0, 1))),
        "bonus27": ((6, 7), 3, ((0, 2), (0, 2))),
    }
    out = dict(hand=[], length=[], wagers=[], template=[])
    for name, (mine, other, wagers) in board.items():
        for _ in range(20):
            for i, side in enumerate(("off", "on")):
                out["hand"].append(hand[name])
                out["length"].append([mine[i], other, 0, 0, 0])
                out["wagers"].append([*wagers[i], 0, 0, 0])
                out["template"].append(f"{name}_{side}")
    out = {k: np.array(v) for k, v in out.items()}
    n = len(out["hand"])
    return dict(out, mask=np.ones((n, 96), bool), target=np.zeros(n, int))


def test_controls_are_graded_as_expected(cases):
    for policy, free, forced in osp.controls(cases):
        for name, row, _ in osp.grade(cases, free, forced):
            assert row["pair"] <= row["minimum"] <= row["average"]
            assert row["pair"] >= row["on"] + row["off"] - 1 - 1e-12
            if policy == "oracle":
                assert row["on"] == row["off"] == row["pair"] == row["shift"] == 1
                assert not osp.flagged(row)
            elif policy == "reversed_oracle":
                assert row["on"] == row["off"] == row["pair"] == 0
                assert row["reversed"] == 1 and row["shift"] == -1
            elif policy == "uniform":
                assert row["shift"] == pytest.approx(0)
                assert row["sampled_pair"] == pytest.approx(row["sampled_on"] * row["sampled_off"])
                assert row["sampled_on"] == pytest.approx(1 / 16)
            else:
                assert row["pair"] == 0 and row["same_action"] == 1 and row["shift"] == 0
            if policy == "fixed_target":
                # Perfect with the target rule on, so one side alone passes it.
                assert (row["on"], row["off"]) == (1, 0)
                assert osp.flagged(row) == (osp.CONCEPT[name] == "on")
                assert osp.fixed(row) == (osp.CONCEPT[name] == "on")
            if policy == "fixed_discard":
                assert osp.fixed(row) == (name == "open")


def test_bins_partition_pairs_and_free_choice_is_separate(cases):
    policies = {name: (free, forced) for name, free, forced in osp.controls(cases)}
    _, forced = policies["oracle"]
    stay = np.eye(96)[np.full(len(forced), 1)]
    free = forced * 0.3 + stay * 0.7
    for _, row, bins in osp.grade(cases, free, forced):
        assert [b["end_low"] for b in bins] == [0.1]
        assert sum(b["pairs"] for b in bins) == row["pairs"]
        assert row["pair"] == 1 and row["free_pair"] == 0


def test_unmatched_pair_is_rejected(cases):
    broken = dict(cases, hand=cases["hand"].copy())
    broken["hand"][0, 0] += 1
    free = np.eye(96)[cases["target"]]
    with pytest.raises(AssertionError):
        osp.pair_table(broken, free, free, "open")


def cell(concept, pair, **extra):
    return dict(concept=concept, pair=pair, type="bonus", stick_concept=0.0, shift=0.0, **extra)


def test_false_passes_and_their_denominators():
    rows = [cell(0.9, 0.1), cell(0.8, 0.5), cell(0.7, 0.0)]
    rows[0]["stick_concept"] = 0.9
    got = osp.false_passes(rows, 0.8, 0.5, "concept")
    assert (got["passed"], got["false_pass"], got["fixed"]) == (2, 1, 1)
    assert got["of_cells"] == pytest.approx(1 / 3) and got["of_passed"] == 0.5
    assert osp.false_passes(rows, 0.95, 0.5, "concept")["of_passed"] is None


def test_reversal_needs_a_margin_on_both_scores():
    a, b, tie = cell(0.9, 0.1), cell(0.5, 0.3), cell(0.88, 0.5)
    assert osp.reversals([[a, b]], "concept", "pair", 0.05) == 1
    assert osp.reversals([[a, tie]], "concept", "pair", 0.05) == 0
    assert osp.reversals([[a, b], [a, tie]], "concept", "pair", 0.05) == 0.5


def test_hollow_rise_requires_flat_pair_and_flat_shift():
    first = cell(0.2, 0.1)
    assert osp.hollow_rise(first, cell(0.6, 0.12), 0.1)
    assert not osp.hollow_rise(first, cell(0.6, 0.4), 0.1)
    assert not osp.hollow_rise(first, dict(cell(0.6, 0.12), shift=0.2), 0.1)
    assert not osp.hollow_rise(first, cell(0.25, 0.1), 0.1)


def test_planned_verdicts():
    wide = dict(open=5, multiplier=0, bonus=3, any=5)
    narrow = dict(open=0, multiplier=0, bonus=5, any=5)
    rare = dict(open=0, multiplier=0, bonus=1, any=1)
    assert osp.verdict_a(dict(v1=wide, confirm=wide)) == "support"
    assert osp.verdict_a(dict(v1=wide, confirm=narrow)) == "partial"
    assert osp.verdict_a(dict(v1=wide, confirm=rare)) == "withdraw"


def test_seed_interval_counts_seeds_and_skips_empty_ones():
    got = osp.seed_interval([0.2, 0.4, None])
    assert got["seeds"] == 2 and got["mean"] == pytest.approx(0.3)
    assert got["high"] - got["mean"] == pytest.approx(12.7062 * 0.1, rel=1e-4)
    assert osp.seed_interval([None])["mean"] is None


def test_pair_bounds_cells_chance_and_points(cases):
    for policy, free, forced in osp.controls(cases):
        for name, row, _ in osp.grade(cases, free, forced):
            assert row["both"] == row["pair"]
            assert row["both"] + row["only_on"] + row["only_off"] + row["neither"] == 1
            assert row["pair_floor"] <= row["pair"] <= row["minimum"]
            # Eight discards tie on the unopened side. All other optima are unique.
            assert row["chance_on"] == 1 / 16
            assert row["chance_off"] == (0.5 if name == "open" else 1 / 16)
            if policy == "oracle":
                assert row["lost_on"] == row["lost_off"] == row["sampled_lost_on"] == 0
            if policy == "fixed_target" and name == "bonus":
                # 10 against 9 without the bonus, 29 against 10 with it.
                assert (row["gap_off"], row["gap_on"], row["lost_off"]) == (1, 19, 1)


@pytest.fixture(scope="module")
def stay():
    return osp.stay_bank()


def test_stay_pairs_change_the_view_but_not_the_best_move(stay):
    from scripts.strategy_bench import digest

    pinned = json.loads((osp.REPO / "configs/one-sided-pairs/stay.json").read_text())
    assert digest(stay) == pinned["cases"]
    gap = osp.stock_gap(stay)
    for name in osp.CONCEPT:
        off, on = osp.sides(stay, name)
        assert len(off) == 160
        assert ((gap[off] == 0) == (gap[on] == 0)).all()
        assert ((gap[off] == 0).sum(1) == 1).all()
        assert (stay["margin"][off] != stay["margin"][on]).all()


def test_only_value_based_control_passes_switch_and_stay(stay):
    policies = {name: forced for name, _, forced in osp.controls(stay)}
    for name in osp.CONCEPT:
        oracle = osp.stay_row(stay, policies["oracle"], name)
        assert oracle["stay_pair"] == 1 and oracle["stay_changed"] == 0
        fixed = osp.stay_row(stay, policies["fixed_target"], name)
        assert fixed["stay_changed"] == 0
        assert fixed["stay_pair"] == (0 if name == "open" else 0.5)
        flip = osp.stay_row(stay, osp.switcher(stay), name)
        assert flip["stay_changed"] == 1 and flip["stay_pair"] == 0


def test_switcher_solves_every_switch_pair():
    from scripts.strategy_fixtures import bank

    data = bank(5, 1, bonus_controls=True)
    targets = data["hand"][np.arange(len(data["hand"])), data["target"] // 12]
    for name in osp.CONCEPT:
        off, on = osp.sides(data, name)
        part = {k: v[np.r_[off, on]] for k, v in data.items()}
        if name == "open":
            part["other"] = np.zeros(len(part["hand"]), int)
        else:
            part["other"] = osp.other_slot(part, np.r_[targets[off], targets[on]])
        act = part["target"].copy()
        act[: len(off)] = 6 if name == "open" else 12 * part["other"][: len(off)]
        probs = np.eye(96)[act]
        assert osp.pair_table(part, probs, probs, name)["on"].all()
        assert osp.pair_table(part, probs, probs, name)["off"].all()


def test_deal_repeats_the_v1_construction():
    from scripts import strategy_fixtures as old

    for name in ("multiplier", "bonus", "open", "bonus20", "bonus27"):
        a, b = np.random.default_rng(3), np.random.default_rng(3)
        (_, deck, control, _), (_, _, actions, _) = old._deal(name, 1, 4, a)
        plays, key, _ = old._recipe(name, 1, 4, b)
        assert osp.deal(plays, key, 1, 4, b) == (deck, control, actions)


def test_confirmation_bank_is_separate_from_v1():
    manifest = json.loads((osp.REPO / "configs/one-sided-pairs/confirm.json").read_text())
    assert manifest["version"] == osp.CONFIRM and manifest["puzzle_seed"] == osp.CONFIRM_SEED
    from scripts.strategy_bench import SPLITS

    assert osp.CONFIRM_SEED not in {s for split in SPLITS.values() for s in split}
