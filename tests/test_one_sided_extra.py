import json

import pytest

from scripts.past import one_sided_extra as extra


def row(model, seed, one_sided, pair, bank="v1", **more):
    return dict(
        model=model, seed=seed, bank=bank, type="bonus", update=1000,
        concept=one_sided, pair=pair, stick_concept=one_sided - pair,
    ) | more  # fmt: skip


def test_planned_rule_per_architecture_and_overall():
    assert [extra.repeat_verdict(n) for n in range(6)] == [
        "withdrawn", "withdrawn", "some", "some", "repeated", "repeated",
    ]  # fmt: skip
    base = dict(concat=5, standard=5)
    assert extra.verdict(base | dict(card=4, mean=5, others=0))["overall"] == "support"
    assert extra.verdict(base | dict(card=1, mean=0, others=5))["overall"] == "withdraw"
    assert extra.verdict(base | dict(card=5, mean=3, others=1))["overall"] == "partial"


def test_events_use_the_original_thresholds_and_keep_collapsed_seeds():
    rows = [
        row("card", 6, 0.8, 0.49),
        row("card", 7, 0.79, 0.0),
        row("card", 8, 1.0, 0.5),
        row("card", 9, 0.0, 0.0),
        row("card", 10, 1.0, 0.0, update=750),
    ]
    got = extra.count_events(rows)["card"]["v1"]
    assert (got["seeds"], got["event_seeds"]) == (4, [6])
    assert got["one_sided_failed"] == [7, 9] and got["pair_passed"] == [8]
    assert got["fixed"] == 0


def test_catalog_requires_planned_runs_but_lists_missing_old_ones(tmp_path):
    root, six = tmp_path / "new", tmp_path / "old"
    for arch in extra.ARCHS:
        (root / f"s6-{arch}").mkdir(parents=True)
        (root / f"s6-{arch}/ready").touch()
    (six / "s1-card").mkdir(parents=True)
    (six / "s1-card/ready").touch()
    jobs, missing = extra.catalog(root, [6], six)
    assert len(jobs) == 4 * 6 and len(missing) == 24 and "s1-card" not in missing
    assert {j["gpu"] for j in jobs if j["seed"] == 6} == {"3060"}
    with pytest.raises(FileNotFoundError):
        extra.catalog(root, [6, 7])


def test_config_must_match_the_six_way_settings(tmp_path):
    text = "model=0 seed=6 learning_rate=0.0003 entropy_coef=0.01 gae_lambda={}\ngamma=1\n"
    (tmp_path / "config.log").write_text(text.format(0.6))
    extra.check_config(tmp_path)
    (tmp_path / "config.log").write_text(text.format(0.8))
    with pytest.raises(ValueError):
        extra.check_config(tmp_path)


def test_v4_record_is_optional(tmp_path):
    job = dict(base=tmp_path, seed=6, model="mean", gpu="3060")
    assert extra.opens(job) is None
    (tmp_path / "arena").mkdir()
    (tmp_path / "arena/s6-mean.json").write_text(json.dumps(dict(opens=0.1)))
    assert extra.opens(job) == dict(opens=0.1)
