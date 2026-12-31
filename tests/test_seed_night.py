import csv
import json

from scripts.past.seed_night import claim, collect, plan


def test_unique_seed_blocks_and_controls(tmp_path):
    blocks = list(plan())
    assert len(blocks) == len({(seed, suite) for seed, suite, _ in blocks})
    for seed, suite, trials in blocks:
        assert seed > 0
        assert len(trials) == len({t.name for t in trials})
        if suite.startswith("gamma"):
            assert trials[0].env["PPO_GAMMA"] == 1
            assert len({t.env["GAE_LAMBDAS"] for t in trials}) == 1
    a, first = claim(tmp_path, "3090", 20000)
    b, second = claim(tmp_path, "3060", 20000)
    assert a != b
    assert first["seed"] == second["seed"] == 1
    assert first["suite"] == "gamma80" and second["suite"] == "gamma60"
    assert json.loads((a / "spec.json").read_text()) == first
    assert claim(tmp_path, "3090", 5) is None
    assert claim(tmp_path, "3090", 120)[1]["suite"] == "short100"


def test_collect_incomplete_record(tmp_path):
    folder = tmp_path / "seed" / "arena"
    folder.mkdir(parents=True)
    (folder / "scores.jsonl").write_text('{"seed":1,"win":0.4}\n{"seed":')
    assert collect(tmp_path) == 1
    with (tmp_path / "results.csv").open() as stream:
        assert list(csv.DictReader(stream)) == [dict(seed="1", win="0.4")]


def test_paired_score_uses_common_seeds(tmp_path):
    from scripts.past.seed_summary import summarize

    for seed in (1, 2, 3):
        directory = tmp_path / str(seed)
        (directory / "arena").mkdir(parents=True)
        spec = dict(
            suite="test", seed=seed, gpu="3090", trials=[dict(name="control"), dict(name="alt")]
        )
        (directory / "spec.json").write_text(json.dumps(spec))
        with (directory / "arena/scores.jsonl").open("w") as stream:
            for name, gap in (("control", 0), ("alt", seed)):
                if seed == 3 and name == "control":
                    continue
                row = dict(
                    **spec,
                    updates=500,
                    name=name,
                    opponent="v4",
                    margin=10 * seed + gap,
                    win=0,
                    opens=0,
                    negative_share=None,
                    all_five=0,
                    bonus_round=0,
                    wager_cards=0,
                    moves_per_round=44,
                    last_lambda=None,
                    identical=True,
                )
                print(json.dumps(row), file=stream)
    alt, control = summarize(tmp_path)
    assert alt["n"] == 2 and alt["delta"] == 1.5 and 6.35 < alt["half95"] < 6.36
    assert alt["negative_share"] is None and control["half95"] == 0


def test_training_seed_after_architecture_header(tmp_path):
    import pytest

    from scripts.past.seed_arena import training_seed

    path = tmp_path / "config.log"
    path.write_text(
        "model=0 opening_limit=1\ndeep_sets=8 actor_parameters=36672 sets_kernel=0\nsets_bonus_weight=1\nmodel=0 seed=2 learning_rate=0.0003\n"
    )
    assert training_seed(path) == 2
    path.write_text("model=0 seed=1\nmodel=1 seed=2\n")
    with pytest.raises(ValueError):
        training_seed(path)


def test_partial_training_does_not_mark_group_done(tmp_path, monkeypatch):
    import pytest

    from scripts.past import seed_night

    (tmp_path / "trained.jsonl").write_text("{}\n")
    monkeypatch.setattr(seed_night, "launch", lambda *args: 0)
    with pytest.raises(RuntimeError, match="partial training"):
        seed_night.training(tmp_path, dict(trials=[{}, {}], gpu="3090"), 0)
    assert not (tmp_path / "done").exists()
