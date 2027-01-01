"""An arbitrary reordering of colors must permute all 96 joint actions."""

import itertools
import struct

import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.deep_sets import VARIANTS, SetsActor, combine, logits
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits


@pytest.mark.parametrize("shape", [s for s in VARIANTS if not s.concat])
def test_color_permutations(shape):
    rng = np.random.default_rng(91)
    x = rng.random(501, dtype=np.float32)
    locations = rng.choice([1, 2, 4, 5, 6], 60)
    locations[[0, 2, 10, 17, 22, 26, 39, 51]] = 0
    locations[[5, 12, 40, 53]] = 3
    x[:420] = np.eye(7)[locations].ravel()
    weights = jnp.asarray(rng.normal(0, 0.07, shape.count), jnp.float32)
    perms = np.array(list(itertools.permutations(range(5))))
    batch = np.tile(x, (len(perms), 1))
    batch[:, :420] = x[:420].reshape(5, 84)[perms].reshape(len(perms), -1)
    batch[:, 423:453] = x[423:453].reshape(6, 5).T[perms].transpose(0, 2, 1).reshape(-1, 30)
    sides = x[471:].reshape(2, 5, 3).transpose(1, 0, 2)
    batch[:, 471:] = sides[perms].transpose(0, 2, 1, 3).reshape(-1, 30)
    z = np.asarray(logits(weights, jnp.asarray(batch))).reshape(-1, 8, 2, 6)
    hand = np.flatnonzero(locations == 0)
    for i, perm in enumerate(perms):
        slots = np.argsort(np.argsort(perm)[hand // 12], kind="stable")
        expected = z[0, slots][..., np.r_[0, 1 + perm]]
        np.testing.assert_allclose(z[i], expected, atol=2e-5)
    np.testing.assert_allclose(z[0, 0], z[0, 1])


@pytest.mark.parametrize("base,expanded", [(0, 4), (2, 5)])
def test_concat_starts_at_mean_and_can_distinguish_colors(base, expanded):
    rng = np.random.default_rng(12)
    weights = rng.normal(0, 0.05, VARIANTS[base].count).astype("f")
    start, size = (88 + 64) * 64, 64 * 64
    block = weights[start : start + size] / 5
    wide = np.concatenate([weights[:start], np.tile(block, 5), weights[start + size :]])
    assert wide.size == VARIANTS[expanded].count
    obs = jnp.zeros((2, 501)).at[:, :56:7].set(1)
    # Swap only the two unheld colors. No slot or pile rank changes.
    obs = obs.at[0, 424].set(1).at[1, 425].set(1)
    ref = logits(jnp.asarray(weights), obs)
    np.testing.assert_allclose(logits(jnp.asarray(wide), obs), ref, atol=1e-6)
    wide[start + size : start + 2 * size] = 1
    result = logits(jnp.asarray(wide), obs)
    assert not np.allclose(result[0, :6:5], result[1, :6:5])


@pytest.mark.parametrize("shape", VARIANTS)
def test_load_and_mask(tmp_path, shape):
    path = tmp_path / "sets.bin"
    count = shape.count + 682 * 512 + 2 * 513 * 512 + 513
    header = struct.pack("<8s8Ii", b"LCPPO00E", count, 512, 256, 4096, 4, 1168, 0, 3, 64000)
    path.write_bytes(header + bytes(count * 12 + 512 * 1168) + b"rng")
    actor, step = load_native(path)
    assert isinstance(actor, SetsActor) and step == 64000
    mask = jnp.arange(96) == 0
    z = policy_logits(actor, jnp.zeros(501), mask)
    assert z[0] == 0 and (z[1:] < -1e6).all()
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Incompatible"):
        load_native(path)


def test_placement_draw_interaction():
    # Two plays have opposite preferences for the same pile vs the stock.
    scores = jnp.zeros((1, 14, 51))
    colors = jnp.array([[0, 0, 1, 1, 2, 2, 3, 4]])
    scores = scores.at[0, :3, 3 + 8].set(jnp.array([1, -1, 1]))
    scores = scores.at[0, 9, 3 + 32 + 8].set(2.0)
    scores = scores.at[0, 10, 3 + 32 + 8].set(1.0)
    assert not combine(scores, colors, False).any()
    z = combine(scores, colors, True)[0]
    assert z[0, 0, 1] > z[0, 0, 0] and z[1, 0, 1] < z[1, 0, 0]
    assert z[2, 0, 1] == 0 and z[2, 0, 2] > 0
    assert not z[:, 1].any()
    # The general term can also score cross-color draws.
    scores = scores.at[0, 2, 3].set(1).at[0, 9, 35].set(1)
    assert combine(scores, colors, True)[0, 2, 0, 1] > 0


def test_paired_contrasts():
    from scripts.past.sets_comparison import compare

    # Each deal appears twice. Moving a win from one seat to the other
    # on the same deal must give a zero paired win difference.
    margins = np.array([[2, 1, -1, 0], [-1, 1, 2, 0], [2, 1, 1, 0], [3, 2, 4, 5]])
    rows = {row["contrast"]: row for row in compare(margins)}
    assert rows["B-A"]["win_half95"] == rows["B-A"]["win"] == 0
    assert rows["C-B"]["win"] == 0.25
    assert rows["D-A"]["lead"] == (14 - 2) / 4
    assert rows["(D-B)-(C-A)"]["win"] == 0.25
    extra = list(compare(np.vstack([margins, margins[3]])))
    assert extra[:-1] == list(rows.values())
    assert extra[-1]["win"] == extra[-1]["lead"] == 0
    concat = {r["contrast"]: r for r in compare(margins, concat=True)}
    assert concat["E-A"]["win"] == 0.25 and concat["F-C"]["win"] == 0.5


def test_color_probe_maps_slots_and_draws_together():
    from scripts.past.sets_color_probe import rotate

    obs = np.arange(501, dtype="f")[None, :]
    obs[:, :420] = 0
    obs[0, 7 * np.array([0, 1, 8, 12, 26, 46, 49, 57])] = 1
    shifted, mapping = rotate(obs, 1)
    # Original last color now comes first. Slot 6 discards and draws color 0.
    assert mapping[0, 6 * 12 + 6 + 1] == 6 + 2
    assert mapping[0, 0] == 2 * 12
    restored, inverse = rotate(shifted, -1)
    np.testing.assert_array_equal(restored, obs)
    np.testing.assert_array_equal(inverse[0, mapping[0]], np.arange(96))


def test_remaining_mean_peak_and_tied_gradient():
    import jax

    from lost_cities_jax.deep_sets import remaining_context

    suits = jnp.array([[[10.0, 0.0], [3.0, 3.0], [3.0, 2.0], [2.0, 1.0], [0.0, 8.0]]])
    hand = jnp.array([[0, 0, 1, 1, 2, 2, 3, 4]])
    ctx = remaining_context(suits, hand)
    np.testing.assert_allclose(ctx[0, 0], [2, 3.5, 3, 8])
    np.testing.assert_allclose(ctx[0, 8], [3.6, 2.8, 10, 8])
    np.testing.assert_allclose(ctx[0, 9], ctx[0, 0])
    np.testing.assert_allclose(ctx[0, 13], [4.5, 1.5, 10, 3])
    grad = jax.grad(lambda x: remaining_context(x, hand)[0, 0].sum())(suits)
    np.testing.assert_allclose(grad[0, :, 0], [0, 0.75, 0.75, 0.25, 0.25])
    np.testing.assert_allclose(grad[0, :, 1], [0, 0.25, 0.25, 0.25, 1.25])


def test_remaining_contrasts():
    from scripts.past.sets_comparison import compare

    margins = np.array([[0, 0, 1, 1], [-1, 1, 1, 1], [1, 1, 1, 1]])
    rows = {row["contrast"]: row for row in compare(margins, remaining=True)}
    assert rows["G-C"]["win"] == 0.5 and rows["G-F"]["win"] == 0.25


def test_arena_checks_resumed_update(monkeypatch, tmp_path):
    from scripts.past import suit_arena

    actor = SetsActor(jnp.zeros(VARIANTS[5].count))
    monkeypatch.setattr(suit_arena, "load_native", lambda _: (actor, 3000 * 128))
    with pytest.raises(ValueError):
        suit_arena.load(tmp_path, None)
    assert suit_arena.load(tmp_path, None, 3000) is actor


def test_auxiliary_targets_and_policy_isolation():
    from lost_cities_jax.deep_sets import auxiliary_loss, auxiliary_targets

    # One wager and 2..8 earn (35 - 20) * 2 + 20. Two bare wagers cost 60.
    obs = jnp.zeros((1, 501)).at[0, :56:7].set(1)
    own = jnp.array([12, *range(15, 22), 24, 25])
    obs = obs.at[0, 7 * own + 1].set(1)
    length, bets, score = auxiliary_targets(obs)
    np.testing.assert_array_equal(length[0], [0, 8, 2, 0, 0])
    np.testing.assert_array_equal(bets[0], [0, 1, 2, 0, 0])
    np.testing.assert_array_equal(score[0], [0, 50, -60, 0, 0])
    weights = jnp.asarray(np.random.default_rng(1).normal(0, 0.1, VARIANTS[7].count), "f")
    policy, pred = logits(weights, obs, with_aux=True)
    np.testing.assert_array_equal(policy, logits(weights[: VARIANTS[5].count], obs))
    assert np.isfinite(auxiliary_loss(pred, obs))


def test_bonus_weight_only_changes_gradients_for_completed_expeditions():
    import jax

    from lost_cities_jax.deep_sets import auxiliary_loss

    obs = jnp.zeros((1, 501))
    for color, n in enumerate((0, 6, 7, 8, 9)):
        obs = obs.at[0, 84 * color + 1 + 7 * jnp.arange(n)].set(1)
    pred = jnp.zeros((1, 5, 18))
    grad = jax.grad(auxiliary_loss)
    ref = grad(pred, obs)
    weighted = grad(pred, obs, 32)
    np.testing.assert_allclose(weighted[:, :3], ref[:, :3])
    np.testing.assert_allclose(weighted[:, 3:], 32 * ref[:, 3:])


def test_length_bins_by_candidate_and_zero_initialization():
    from lost_cities_jax.deep_sets import length_features

    cards = jnp.zeros((1, 5, 12, 7))
    for c, n in enumerate([0, 1, 7, 8, 12]):
        cards = cards.at[0, c, :n, 1].set(1)
    hand = jnp.array([[0, 1, 13, 14, 31, 32, 44, 45]])
    features = np.asarray(length_features(cards, hand))[0]
    indices = [0, 0, 1, 1, 7, 7, 8, 8, -1, 0, 1, 7, 8, 12]
    expected = np.eye(16)[indices]
    expected[8] = 0
    np.testing.assert_array_equal(features, expected)
    w = np.random.default_rng(99).normal(0, 0.05, VARIANTS[5].count).astype("f")
    start = (88 + 416) * 64
    wide = np.concatenate([w[:start], np.zeros(16 * 64, "f"), w[start:]])
    assert len(wide) == VARIANTS[8].count
    obs = jnp.zeros((1, 501)).at[:, :420].set(cards.reshape(1, 420))
    obs = obs.at[0, 7 * hand[0]].set(1)
    np.testing.assert_allclose(logits(wide, obs), logits(w, obs), atol=1e-6)
