import json
import sys

import pytest

from scripts.lc_review import describe, line, main


def move(folder, n, actions, seed="s"):
    row = dict(
        seed=seed,
        mode=3,
        game=folder.name,
        id=f"{n:032x}",
        actions=actions,
        time=str(n),
        action=actions[-1],
        round=1,
        turn=len(actions),
        player=(len(actions) - 1) % 2,
        before=dict(
            carry=[0, 0],
            round=dict(
                cardLoc=[1, 2, 3, 4] + [0] * 56,
                deckOrder=list(range(60)),
                drawPtr=58,
                piles=[[]] * 5,
            ),
        ),
        score=[-16, 0],
        done=False,
        card=5,
        placeType=0,
        drawSource=0,
        drawn=35,
    )
    (folder / f"{len(actions):04d}-{n:032x}.json").write_text(json.dumps(row))


def test_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "runs/records/f" / ("a" * 32)
    folder.mkdir(parents=True)
    move(folder, 1, [0])
    move(folder, 2, [0, 12])
    move(folder, 3, [0, 12, 24])
    move(folder, 4, [0, 36])
    rows = line(folder)
    assert [r["action"] for r in rows] == [0, 36]
    ply, text = describe(rows, None)
    assert ply == 1 and "★1" in text and "2 / 1 / 상대" in text
    assert "상대 손" in text and "보라10" in text
    with pytest.raises(ValueError):
        describe(rows, 3)
    monkeypatch.setattr(sys, "argv", ["lc_review", "--pin", "--game", "aaa", "--ply", "2"])
    main()
    assert (tmp_path / "runs/advisor/game").read_text() == folder.name
    assert "★2" in next(tmp_path.glob("runs/advisor/cases/*/*/review.md")).read_text()
    monkeypatch.setattr(sys, "argv", ["lc_review", "--unpin"])
    main()
    assert not (tmp_path / "runs/advisor/game").exists()


def test_missing(tmp_path):
    move(tmp_path, 1, [0, 12])
    with pytest.raises(ValueError, match="Missing"):
        line(tmp_path)


def test_undo_branch(tmp_path):
    old, new, other = (tmp_path / (c * 32) for c in "abc")
    for folder in (old, new, other):
        folder.mkdir()
    move(old, 1, [0])
    move(old, 2, [0, 12])
    move(old, 3, [0, 12, 24])
    move(new, 4, [0, 12, 36])
    move(other, 5, [0], seed="t")
    rows = line(new)
    assert [r["action"] for r in rows] == [0, 12, 36]
    assert [r["game"] for r in rows] == [old.name, old.name, new.name]
    assert describe(rows, 1)[1].startswith(f"# {new.name}")
    move(other, 6, [0, 12, 36], seed="t")
    with pytest.raises(ValueError, match="move 2"):
        line(other)
