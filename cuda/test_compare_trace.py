from compare_trace import compare


def test_trace_compare(tmp_path, capsys):
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = "1\t0\t0\tact.games\t0000000000000000\n"
    second = "1\t2\t3\tadam.w\t0000000000000001\n"
    left.write_text(first + second)
    right.write_text(first + second)
    assert compare(left, right) == 0
    right.write_text(first + second.replace("0001", "0002"))
    assert compare(left, right) == 1
    assert "update=1 epoch=2 minibatch=3 output=adam.w" in capsys.readouterr().out
    right.write_text(first)
    assert compare(left, right) == 2
    right.write_text(first * 2)
    assert compare(left, right) == 2
    left.write_text("broken")
    right.write_text("broken")
    assert compare(left, right) == 2
    left.write_text("")
    right.write_text("")
    assert compare(left, right) == 2
