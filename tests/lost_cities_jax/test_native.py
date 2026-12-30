"""Compatibility of the native CUDA layout with the JAX evaluation policy."""

import struct
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.card_head import SplitCardActor, conditional_draw_logits
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits


def test_native_split_marginal(tmp_path):
    count = 1_706_593 + 610
    state = np.zeros(3 * count, dtype="<f4")
    # Three legal placements, with respectively one, two and three draw choices.
    # The MLP heavily favors the second placement, which must not change its mass.
    bias = (501 + 1) * 512 + 2 * 513 * 512 + 512 * 96
    state[bias + 6 : bias + 8] = [100, 100 + np.log(3)]
    state[count - 2] = np.log(2)  # play twice as likely as discard
    path = tmp_path / "split.bin"
    header = struct.pack("<8s8Ii", b"LCPPO00S", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, step = load_native(path)
    assert isinstance(net, SplitCardActor) and step == 128
    mask = jnp.zeros((1, 96), bool).at[0, jnp.array([0, 6, 7, 12, 13, 14])].set(True)
    logits = policy_logits(net, jnp.zeros((1, 501)), mask)
    p = jax.nn.softmax(logits).reshape(16, 6)
    np.testing.assert_allclose(p.sum(1)[:3], [0.4, 0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(p[1, :2], [0.05, 0.15], atol=1e-6)
    assert not p[3:].any()


def test_draw_gradient_with_empty_and_singleton_groups():
    mask = jnp.array([True] + [False] * 11 + [True, False, True, False, False, False])
    weights = jnp.arange(18.0)
    grad = jax.grad(lambda x: (conditional_draw_logits(x, mask) * weights).sum())(jnp.zeros(18))
    np.testing.assert_allclose(grad, [0.0] * 12 + [-1, 0, 1, 0, 0, 0])


def test_native_actor_layout(tmp_path):
    # A single nonzero path through four column-major CUDA matrices.
    state = np.zeros(3 * 1_706_593, dtype="<f4")
    offset = 0
    for width, out, src, dst in [
        (501, 512, 500, 333),
        (512, 512, 333, 100),
        (512, 512, 100, 511),
        (512, 96, 511, 95),
    ]:
        state[offset + dst + out * src] = 2
        offset += width * out
        state[offset + dst] = 1
        offset += out
    state[offset:] = 99  # Critic and optimizer must never enter the actor.
    path = tmp_path / "state.bin"
    path.write_bytes(struct.pack("<i", 128000) + state.tobytes())
    net, step = load_native(path)
    assert step == 128000
    logits = policy_logits(net, jnp.ones((1, 501)), jnp.ones((1, 96), dtype=bool))
    np.testing.assert_array_equal(logits[0, :-1], 0)
    assert float(logits[0, -1]) == 31

    # Evaluation uses only the old model payload within the new checkpoint.
    header = struct.pack("<8s8I", b"LCPPO002", 1_706_593, 512, 256, 4096, 4, 1168, 0, 3)
    checkpoint = header + path.read_bytes() + bytes(512 * 1168) + b"rng"
    path.write_bytes(checkpoint)
    restored, restored_step = load_native(path)
    assert restored_step == step
    for before, after in zip(net, restored, strict=True):
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)
    # Same packed weights, but the only nonzero path uses excluded channel 500.
    path.write_bytes(b"LCPPO00P" + checkpoint[8:])
    pure, pure_step = load_native(path)
    assert isinstance(pure, MinimalActor) and pure_step == step
    pure_logits = policy_logits(
        pure, jnp.ones((1, 501)), jnp.ones((1, 96), dtype=bool),
        state=SimpleNamespace(carry=jnp.zeros((1, 2))), who=jnp.array([0]),
    )
    assert float(pure_logits[0, -1]) == 15
    path.write_bytes(checkpoint[:-1])
    with pytest.raises(ValueError, match="Incompatible"):
        load_native(path)

    state[-1] = np.nan
    path.write_bytes(struct.pack("<i", 128000) + state.tobytes())
    with pytest.raises(ValueError, match="Adam"):
        load_native(path)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="size"):
        load_native(path)


def test_card_id_output_follows_cards_across_slots(tmp_path):
    count = 1_706_593 + 513 * (720 - 96)
    state = np.zeros(3 * count, dtype="<f4")
    bias = (502 + 513 * 2 + 720) * 512
    state[bias : bias + 720] = np.arange(720)
    path = tmp_path / "state.bin"
    header = struct.pack("<8s8Ii", b"LCPPO00I", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, step = load_native(path)
    assert step == 128
    hands = np.array([[8, 10, 12, 24, 30, 48, 57, 59], [0, 3, 8, 9, 28, 41, 52, 56]])
    obs = np.zeros((2, 501), np.float32)
    obs[np.arange(2)[:, None], hands * 7] = 1
    mask = jnp.ones((2, 96), dtype=bool)
    scores = policy_logits(net, jnp.asarray(obs), mask)
    expected = 12 * hands[:, :, None] + np.arange(12)
    np.testing.assert_array_equal(scores.reshape(2, 8, 12), expected)
    np.testing.assert_array_equal(scores[0, :12], scores[1, 24:36])
    masked = policy_logits(net, jnp.asarray(obs), mask.at[1, 24].set(False))
    assert masked[1, 24] < -1e6 and masked[0, 0] == 96


def test_native_card_input(tmp_path):
    count = 1_706_593 + 128 * 512
    state = np.zeros(3 * count, dtype="<f4")
    # Route the last slot's rank through the ordinary dense network.
    offset = 0
    for width, src in [(629, 501 + 7 * 16 + 1), (512, 0), (512, 0)]:
        state[offset + src * 512] = 1
        offset += (width + 1) * 512
    state[offset + 33] = 10
    path = tmp_path / "state.bin"
    header = struct.pack("<8s8Ii", b"LCPPO00X", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, step = load_native(path)
    assert step == 128
    obs = np.zeros((2, 501), np.float32)
    obs[:, np.arange(3, 10) * 7] = 1
    obs[0, 10 * 7] = obs[1, 11 * 7] = 1
    logits = policy_logits(net, jnp.asarray(obs), jnp.ones((2, 96), dtype=bool))
    np.testing.assert_allclose(logits[:, 33], [9, 10])


def test_native_card_residual(tmp_path):
    # Route the first hand card's rank through one unit to play/discard.
    base = 1_706_593
    count = base + 610
    state = np.zeros(3 * count, dtype="<f4")
    state[count:] = 99
    head = state[base:count]
    head[32 + 7] = 10
    head[512 + 7] = -3
    head[544 + 14 : 544 + 16] = [2, -1]
    head[608:] = [0.5, -0.5]
    path = tmp_path / "state.bin"
    header = struct.pack("<8s8Ii", b"LCPPO002", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, step = load_native(path)
    assert step == 128
    obs = np.zeros((1, 501), np.float32)
    obs[0, np.arange(4, 12) * 7] = 1
    logits = policy_logits(net, jnp.asarray(obs), jnp.ones((1, 96), dtype=bool))
    ranks = np.arange(3, 11) - 3
    expected = np.stack([2 * ranks + 0.5, -ranks - 0.5], axis=1)
    np.testing.assert_allclose(logits[0].reshape(8, 2, 6), np.repeat(expected[..., None], 6, 2))
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="Incompatible"):
        load_native(path)


def test_native_independent_card_heads(tmp_path):
    base = 1_706_593
    count = base + 8 * 610
    weights = np.zeros(3 * count, dtype="<f4")
    slots = weights[base:count].reshape(8, 610)
    slots[:, 32] = 10  # Each slot reads its own card rank.
    slots[:, 544] = np.arange(1, 9)
    slots[:, 609] = -np.arange(8)
    path = tmp_path / "independent.bin"
    header = struct.pack("<8s8Ii", b"LCPPO002", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path.write_bytes(header + weights.tobytes() + bytes(512 * 1168) + b"rng")
    net, _ = load_native(path)
    obs = np.zeros((1, 501), np.float32)
    obs[0, np.arange(4, 12) * 7] = 1
    logits = policy_logits(net, jnp.asarray(obs), jnp.ones((1, 96), dtype=bool))
    expected = np.stack([np.arange(3, 11) * np.arange(1, 9), -np.arange(8)], axis=1)
    np.testing.assert_allclose(logits.reshape(8, 2, 6), np.repeat(expected[..., None], 6, 2))


def test_raw_head_uses_same_color_masks_and_deck_only(tmp_path):
    base = 1_706_593
    count = base + 1666
    state = np.zeros(3 * count, dtype="<f4")
    head = state[base:count]
    # Candidate, hand, own expedition, opponent expedition, deck.
    head[np.array([3, 12 + 4, 24 + 5, 36 + 6, 48]) * 32] = [1, 2, 4, 8, 16]
    head[1600] = 1
    header = struct.pack("<8s8Ii", b"LCPPO002", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path = tmp_path / "raw.bin"
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, _ = load_native(path)
    obs = np.zeros((2, 501), np.float32)
    obs[:, np.array([3, 4, 15, 16, 27, 28, 39, 40]) * 7] = 1
    obs[:, 5 * 7 + 1] = 1
    obs[:, 18 * 7 + 2] = 1
    obs[:, 420] = 0.5
    obs[1, 421:] = 1  # Engineered features cannot affect this residual.
    logits = policy_logits(net, jnp.asarray(obs), jnp.ones((2, 96), dtype=bool))
    expected = np.array([15, 14, 19, 18, 11, 10, 11, 10])
    np.testing.assert_array_equal(
        logits.reshape(2, 8, 2, 6)[:, :, 0], np.broadcast_to(expected[:, None], (2, 8, 6))
    )


def test_native_attention_two_heads(tmp_path):
    # One head weights high ranks, the other low. Both attend to all eight
    # cards. Read their results from separate play/discard output channels.
    base = 1_706_593
    count = base + 4706
    state = np.zeros(3 * count, dtype="<f4")
    head = state[base:count]
    head[32] = 10
    head[512 + 1] = 1
    qkv = head[610:-1024].reshape(32, 96)
    qkv[1, [0, 16]] = [4, -4]
    qkv[0, [32, 48, 64, 80]] = 1
    proj = head[-1024:].reshape(32, 32)
    proj[0, 2] = proj[16, 3] = 1
    head[544 + 2 * 2] = head[544 + 2 * 3 + 1] = 1
    header = struct.pack("<8s8Ii", b"LCPPO002", count, 512, 256, 4096, 4, 1168, 0, 3, 128)
    path = tmp_path / "attention.bin"
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, _ = load_native(path)
    obs = np.zeros((1, 501), np.float32)
    obs[0, np.arange(4, 12) * 7] = 1
    logits = policy_logits(net, jnp.asarray(obs), jnp.ones((1, 96), dtype=bool))
    ranks = np.arange(3, 11)
    scores = [np.average(ranks, weights=np.exp(sign * ranks)) for sign in (1, -1)]
    expected = np.broadcast_to(np.array(scores)[None, :, None], (8, 2, 6))
    np.testing.assert_allclose(logits[0].reshape(8, 2, 6), expected, atol=2e-6)


@pytest.mark.parametrize("draw", [False, True])
def test_native_suit_routing(tmp_path, draw):
    count = 1_706_593 + (3 if draw else 2) * 610
    state = np.zeros(3 * count, dtype="<f4")
    exp = state[1_706_593 + 610 : 1_706_593 + 1220]
    # Copy each color's discard rank to its play output, penalize discards.
    exp[32] = exp[544] = 1
    exp[609] = -2
    if draw:
        state[count - 2 : count] = [3, -4]
    header = struct.pack("<8s8Ii", b"LCPPO002", count, 512, 256, 4096, 4, 1168, 0, 3, 64000)
    path = tmp_path / "suits.bin"
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168) + b"rng")
    net, step = load_native(path)
    assert step == 64000
    obs = np.zeros((2, 501), np.float32)
    # Same color 5 and 9, with a 7 available. Second example swaps colors.
    for row, base in enumerate((0, 12)):
        obs[row, (base + np.array([6, 10])) * 7] = 1
        obs[row, np.arange(24, 30) * 7] = 1
        obs[row, (base + 8) * 7 + 3] = 1
        obs[row, (12 - base) * 7 + 3] = 1  # Other color has an investment.
    z = policy_logits(net, jnp.asarray(obs), jnp.ones((2, 96), bool)).reshape(2, 8, 2, 6)
    for i in (0, 1):
        np.testing.assert_allclose(z[i, :3, 0, 0], [0.7, 0.7, 0])
        np.testing.assert_allclose(z[i, :, 1, 0], -2)
        np.testing.assert_allclose(z[i, :2, 0, i + 1], [3.7, -3.3] if draw else [0.7, 0.7])
        np.testing.assert_allclose(z[i, :2, 0, 2 - i], 3.7 if draw else 0.7)


def test_card_residual_follows_color_swap_and_resorted_hand():
    from lost_cities_jax.card_head import card_delta

    rng = np.random.default_rng(0)
    obs = np.zeros((2, 501), np.float32)
    # Swapping colors 0 and 1 moves both cards of color 0 behind color 1.
    obs[0, np.array([6, 10, 15, 24, 25, 26, 31, 52]) * 7] = 1
    obs[0, 8 * 7 + 3] = 1
    obs[0, 12 * 7 + 3] = 1
    obs[0, 4 * 7 + 1] = 1
    obs[0, 423] = 0.3
    obs[1, :420] = obs[0, :420].reshape(5, 84)[[1, 0, 2, 3, 4]].ravel()
    obs[1, 424] = 0.3

    def weights(*shape):
        return jnp.asarray(rng.standard_normal(shape), dtype=jnp.float32)

    head = {
        "shared": {"kernel": weights(16, 32), "bias": weights(32)},
        "placement": {"kernel": weights(32, 2), "bias": weights(2)},
    }
    for extra in (None, "expedition", "draw"):
        if extra:
            head[extra] = weights(610)
        original, swapped = np.asarray(card_delta(head, jnp.asarray(obs))).reshape(2, 8, 2, 6)
        expected = original[[2, 0, 1, 3, 4, 5, 6, 7]][..., [0, 2, 1, 3, 4, 5]]
        np.testing.assert_allclose(swapped, expected, atol=1e-5)
