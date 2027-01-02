import json
import os
import time

import pytest
import yaml

from scripts import runs


@pytest.fixture
def place(tmp_path, monkeypatch):
    (tmp_path / "runs/tmp").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/pueue"
    fake.write_text('#!/bin/sh\necho "$@" >> calls\necho 7\n')
    fake.chmod(0o755)
    (tmp_path / "base.yaml").write_text("run:\n  seed: 3\n  artifact_root: elsewhere\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def read(path):
    return json.loads((path / "run.json").read_text())


def start(*command, name="a-s3"):
    options = ["--why", "does it work", "--gpu", "radeon", "--config", "base.yaml"]
    runs.main(["start", name, *options, "--", *command])


def test_start_and_job(place):
    start("sh", "-c", "cat {config} && mkdir {run}/update0300 {run}/update1000")
    run = place / "runs/tmp/a-s3"
    assert read(run)["status"] == "queued" and read(run)["task"] == "7"
    assert yaml.safe_load((run / "config.yaml").read_text())["run"] == {
        "seed": 3,
        "artifact_root": "runs/tmp/a-s3",
    }
    assert "--group radeon" in (place / "calls").read_text()
    with pytest.raises(SystemExit):  # a name is used once
        start("true")
    with pytest.raises(SystemExit):  # not finished
        runs.main(["keep", "a-s3", "--why", "x"])
    with pytest.raises(SystemExit) as end:
        runs.main(["_job", "a-s3"])
    assert end.value.code == 0
    assert read(run)["status"] == "done" and "seed: 3" in (run / "log").read_text()

    runs.main(["keep", "a-s3", "--why", "table 3"])
    home = place / "runs/keep/a-s3"
    assert (home / "update1000").is_dir() and not (home / "update0300").exists()
    assert (run / "update0300").is_dir()  # left behind, not deleted
    assert read(home)["kept_why"] == "table 3"
    assert "| a-s3 | radeon |" in (place / "docs/kept-runs.md").read_text()


def test_failure_is_recorded(place):
    start("sh", "-c", "exit 4")
    with pytest.raises(SystemExit) as end:
        runs.main(["_job", "a-s3"])
    assert end.value.code == 4
    assert read(place / "runs/tmp/a-s3")["status"] == "failed"


def test_labels_are_required(place):
    for options in (
        ["a", "--gpu", "3090"],
        ["a", "--gpu", "3090", "--why", " "],
        ["A b", "--why", "x"],
    ):
        with pytest.raises(SystemExit):
            runs.main(["start", *options, "--", "true"])
    assert not list((place / "runs/tmp").iterdir())


def test_stale_only_lists(place, capsys):
    for name, days in (("old", 30), ("new", 1)):
        path = place / "runs/tmp" / name
        path.mkdir()
        (path / "x").write_text("x")
        for p in (path / "x", path):
            os.utime(p, (time.time() - days * 86400,) * 2)
    runs.main(["stale"])
    out = capsys.readouterr().out
    assert "runs/tmp/old  no label" in out and "runs/tmp/new" not in out
    assert (place / "runs/tmp/old/x").exists()
