from scripts.past.sets_review import end_options, flips


def test_bonus_overrides_multiplier():
    # Red 10 completes eight, blue 9 has two wagers.
    options = end_options([11, 22], [[3, 5, 6, 7, 8, 9, 10], [12, 13, 16], [], [], []])
    assert options[11] == (30, 10, 30)
    assert options[22] == (27, 27, 9)
    assert flips(options, 1)
    assert not flips(options, 2)


def test_multiplier_and_tie():
    options = end_options([10, 23, 3], [[0, 4], [15], [], [], []])
    assert 3 not in options
    assert options[10] == (18, 18, 9)
    assert flips(options, 2)
    assert not flips(end_options([6, 23], [[0, 4], [15], [], [], []]), 2)


def test_discard_beats_any_open():
    options = end_options([0, 11, 23], [[] for _ in range(5)])
    assert max(options, key=options.get) == -1
    assert not flips(options, 1)
    assert not flips(options, 2)
