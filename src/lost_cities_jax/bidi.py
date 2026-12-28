"""FP32 evaluation and mixed precision check for the native bidi actor."""

import struct
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

COUNT = 1206 * 64
CRITIC = (682 + 513 * 2) * 512 + 513
VALUE_TRANSFORMER = 681 * 64 + 6 * 64**2 + 64
SHAPE_HEADERS = (b"LCPT", b"LCPV", b"LCPU", b"LCPI", b"LCPR", b"LCPF", b"LCPJ", b"LCPK")


@jax.tree_util.register_static
class Shape(NamedTuple):
    depth: int = 2
    repeat: int = 1
    width: int = 64
    ff: int = 64
    mix: int = 0
    norm: int = 0  # 0 post, 1 pre, 2 pre with a final RMSNorm

    @property
    def slab(self):
        return self.width * (4 * self.width + 2 * self.ff)

    @property
    def count(self):
        return 438 * self.width + self.depth * self.slab


class BidiActor(NamedTuple):
    weights: jax.Array
    shape: Shape = Shape()


class MinimalActor(NamedTuple):
    base: tuple


def minimal_features(obs, carry, who):
    """Keep only card locations, deck, turn, prior-round carry and round ID."""
    i = jnp.arange(len(who))
    previous = carry[i, who] - carry[i, 1 - who]
    x = jnp.zeros_like(obs).at[:, :421].set(obs[:, :421])
    x = x.at[:, 422].set(obs[:, 422])
    x = x.at[:, 454].set(jnp.clip(previous / 75.0, -2.0, 2.0))
    return x.at[:, 464:467].set(obs[:, 464:467])


def read_bidi(raw, path):
    if len(raw) < 44:
        raise ValueError(f"Truncated transformer checkpoint {path}")
    magic, count, games, turns, batch, epochs, size, seed, rng, step = struct.unpack_from(
        "<8s8Ii", raw
    )
    shape = Shape()
    tag = magic[:4]
    critic_size = CRITIC
    if tag == b"LCPK":
        # K describes the independent critic. The policy always has one
        # 64-wide pre-norm block, including in legacy 1x64 checkpoints.
        depth, repeat, width, ff = magic[4], magic[5], 16 * magic[6], 16 * magic[7]
        if not (1 <= depth <= 8 and repeat == 1 and width in (64, 128) and ff == 64):
            raise ValueError(f"Invalid transformer critic shape {path}")
        critic_size = width * (682 + depth * (4 * width + 2 * ff))
        shape = Shape(depth=1, norm=1)
    elif tag in SHAPE_HEADERS:
        shape = Shape(
            magic[4],
            magic[5],
            16 * magic[6],
            16 * magic[7],
            {b"LCPU": 1, b"LCPI": 2}.get(magic[:4], 0),
            {b"LCPR": 1, b"LCPF": 2, b"LCPJ": 1}.get(tag, 0),
        )
    elif magic != b"LCPPO00D":
        raise ValueError("Unknown transformer checkpoint")
    if (
        not 1 <= shape.depth <= 8
        or not 1 <= shape.repeat <= 6
        or shape.width not in (64, 128)
        or shape.ff not in (64, 128, 256, 512)
        or (tag == b"LCPJ" and shape != Shape(depth=1, norm=1))
        or count != shape.count + critic_size
        or (games, turns, batch, epochs, size) != (512, 256, 4096, 4, 1168)
        or len(raw) != 44 + 12 * count + games * size + rng
        or not 0 < rng < 16384
        or step < 0
        or step % 128
    ):
        raise ValueError(f"Invalid transformer checkpoint {path}")
    values = np.frombuffer(raw, "<f4", 3 * count, 44)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite transformer parameters in {path}")
    return BidiActor(jax.device_put(values[: shape.count]), shape), step


def logits(w, obs, mixed=False, shape=Shape()):
    """Use minimal_features to replace the active score before calling."""

    def cast(v):
        return v.astype(jnp.bfloat16).astype(jnp.float32) if mixed else v

    def norm(v):
        return cast(v * jax.lax.rsqrt(jnp.mean(v**2, -1, keepdims=True) + 1e-5))

    b = len(obs)
    depth, repeat, d, ff, mix, mode = shape
    w = cast(w)
    locations = obs[:, :420].reshape(b, 60, 7).argmax(2)
    ids = locations + jnp.arange(60) * 7
    cards = w[: 420 * d].reshape(420, d)[ids]
    aux = obs[:, jnp.array([420, 422, 454, 464, 465, 466])]
    glob = aux @ w[420 * d : 426 * d].reshape(6, d)
    x = jnp.concatenate((cards, cast(glob)[:, None, :]), axis=1)
    # Unlike the CUDA kernel, retain natural token order until final readout.
    for i in range(depth * repeat):
        pos = 426 * d + (i % depth) * shape.slab
        wqkv = w[pos : pos + 3 * d * d].reshape(d, 3 * d)
        wo = w[pos + 3 * d * d : pos + 4 * d * d].reshape(d, d)
        up = w[pos + 4 * d * d : pos + 4 * d * d + d * ff].reshape(d, ff)
        down = w[pos + 4 * d * d + d * ff : pos + shape.slab].reshape(ff, d)
        a = norm(x) if mode else x
        q, k, v = cast(a @ wqkv).reshape(b, 61, 3, d // 16, 16).transpose(2, 0, 3, 1, 4)
        if i == depth * repeat - 1:
            hand = jax.vmap(lambda row: jnp.nonzero(row == 0, size=8)[0])(locations)
            x = x[jnp.arange(b)[:, None], hand]
            q = jnp.take_along_axis(q, hand[:, None, :, None], axis=2)
        if mix == 2:
            context = (
                jnp.take_along_axis(v, hand[:, None, :, None], axis=2)
                if i == depth * repeat - 1
                else v
            )
        elif mix == 1:
            mean = v.sum(axis=2, keepdims=True) * cast(jnp.asarray(1.0 / 61, dtype=jnp.float32))
            context = jnp.broadcast_to(mean, q.shape)
        else:
            probs = jax.nn.softmax((q @ k.swapaxes(-1, -2)) * 0.25, axis=-1)
            context = cast(probs) @ v
        z = cast(context).transpose(0, 2, 1, 3).reshape(x.shape)
        if mode:
            x = cast(x + cast(z @ wo))
            x = cast(x + jax.nn.relu(cast(norm(x) @ up)) @ down)
        else:
            x = norm(x + cast(z @ wo))
            x = norm(x + cast(jax.nn.relu(cast(x @ up)) @ down))
    if mode == 2:
        x = norm(x)
    return (x @ w[-d * 12 :].reshape(d, 12)).reshape(b, 96)
