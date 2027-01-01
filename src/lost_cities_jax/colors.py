"""Transformer over five color tokens and one global token.

The input is the full actor observation of the standard MLP, split by color. All
colors share every weight, so swapping two colors in the position swaps the
corresponding move logits.

``cuda/colors.cu`` runs whole passes of the actor and the critic on NVIDIA GPUs. On Radeon GPUs
``rocm/colors.hip`` holds the steps of a pass. Both replace the generic code for BF16 at
the default width and serve rollouts and updates alike.
"""

import ctypes
import os
from functools import cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

N_COLORS = 5
TOKENS = N_COLORS + 1
HAND = 8
VIEW = 501
# Columns of a token's input row. Colors use 12 cards x 7 locations, 6 expedition and 6
# live-point values and a bias. The global row uses 3 deck and clock features, 18 score
# and round features and a bias. The other columns stay zero.
INPUTS = 128
# Columns of a token's output row. Colors score placing or discarding each of 12 cards:
# a score, an extra when drawing from the same color, and a vector that couples the
# placement with any draw. All tokens then score drawing from their pile, or for the
# global token from the stock, with a coupling vector. The last 7 columns are unused.
RANK = 8
MOVE = 2 + RANK
DRAW = 24 * MOVE
OUTPUTS = 256
POOL = 256
CRITIC_CHUNK = 65536  # Positions per product
CRITIC_INPUTS = INPUTS + 36  # Token rows of the critic add 3 hidden values per card


@jax.tree_util.register_static
class Shape(NamedTuple):
    width: int = 128
    depth: int = 2
    head: int = 32  # Width of one attention head
    uniform: bool = False  # Ablation: every token averages all tokens equally
    ffn: int = 2  # Hidden width of the per-token MLP, in token widths


class ColorActor(NamedTuple):
    weights: dict
    shape: Shape = Shape()


def init_weights(key, shape=Shape()):
    d = shape.width
    keys = iter(jax.random.split(key, 2 + 4 * shape.depth))

    def matrix(rows, cols, scale=1.0):
        return scale * rows**-0.5 * jax.random.normal(next(keys), (rows, cols), jnp.float32)

    # Input rows are sparse: scale by about 16 nonzero entries instead of all columns.
    weights = {"embed": matrix(INPUTS, d, (INPUTS / 16) ** 0.5)}
    for i in range(shape.depth):
        residual = (2 * shape.depth) ** -0.5
        weights[f"block{i}"] = {
            "qkv": matrix(d, 3 * d),
            "out": matrix(d, d, residual),
            "up": matrix(d, shape.ffn * d, 2**0.5),
            "down": matrix(shape.ffn * d, d, residual),
        }
    # Start close to uniform play. Draw vectors keep full scale so that couplings can learn.
    scale = jnp.full(OUTPUTS, 0.1).at[DRAW + 1 :].set(1.0)
    weights["head"] = matrix(d, OUTPUTS) * scale
    return weights


def tokens(obs):
    """[b, 501] views to [b * 6, 128] token rows, the global token last."""
    b = len(obs)
    one = jnp.ones((b, 1), obs.dtype)
    color = jnp.concatenate(
        [
            obs[:, :420].reshape(b, 5, 84),
            obs[:, 423:453].reshape(b, 6, 5).swapaxes(1, 2),
            obs[:, 471:].reshape(b, 2, 5, 3).swapaxes(1, 2).reshape(b, 5, 6),
            jnp.broadcast_to(one[:, None], (b, 5, 1)),
        ],
        axis=-1,
    )
    glob = jnp.concatenate([obs[:, 420:423], obs[:, 453:471], one], axis=-1)[:, None]
    color = jnp.pad(color, ((0, 0), (0, 0), (0, INPUTS - 97)))
    glob = jnp.pad(glob, ((0, 0), (0, 0), (97, INPUTS - 97 - 22)))
    return jnp.concatenate([color, glob], axis=1).reshape(TOKENS * b, INPUTS)


def _norm(v):
    v32 = v.astype(jnp.float32)
    return (v32 * jax.lax.rsqrt(jnp.mean(v32**2, -1, keepdims=True) + 1e-5)).astype(v.dtype)


def attend(qkv, head, uniform=False):
    """Attention among the tokens of each position. Six tokens are few enough to write
    every product elementwise, which avoids thousands of tiny matrix products."""
    n, d = len(qkv), qkv.shape[1] // 3
    x = qkv.reshape(n // TOKENS, TOKENS, 3, d // head, head).astype(jnp.float32)
    if uniform:
        mean = x[:, :, 2].mean(1, keepdims=True)
        return jnp.broadcast_to(mean, x[:, :, 2].shape).reshape(n, d).astype(qkv.dtype)
    q, k, v = x[:, :, None, 0], x[:, None, :, 1], x[:, None, :, 2]
    p = jax.nn.softmax((q * k).sum(-1) * head**-0.5, axis=2)
    return (p[..., None] * v).sum(2).reshape(n, d).astype(qkv.dtype)


def combine(obs, out):
    """[b * 6, 256] token outputs to FP32 logits [b, 96], ordered as
    [8 sorted hand slots, play or discard, stock or 5 piles]."""
    b = len(obs)
    out = out.astype(jnp.float32).reshape(b, TOKENS, OUTPUTS)
    held = obs[:, :420].reshape(b, 60, 7)[:, :, 0] != 0
    hand = jax.lax.top_k(held, HAND)[1]
    moves = out[:, :5, :DRAW].reshape(b, 60, 2, MOVE)
    move = jnp.take_along_axis(moves, hand[:, :, None, None], axis=1)[:, :, :, None]
    draw = jnp.roll(out[:, :, DRAW : DRAW + 1 + RANK], 1, axis=1)[:, None, None]
    pair = (move[..., 2:] * draw[..., 1:]).sum(-1) * RANK**-0.5
    own = move[..., 1] * (jnp.arange(6) == hand[:, :, None, None] // 12 + 1)
    return (move[..., 0] + own + draw[..., 0] + pair).reshape(b, 96)


def generic_block(block, h, shape):
    qkv = _norm(h) @ block["qkv"]
    h = h + attend(qkv, shape.head, shape.uniform) @ block["out"]
    return h + jax.nn.relu(_norm(h) @ block["up"]) @ block["down"]


def generic_logits(w, obs, shape):
    h = tokens(obs) @ w["embed"]
    for i in range(shape.depth):
        h = generic_block(w[f"block{i}"], h, shape)
    return combine(obs, _norm(h) @ w["head"])


HIP_KERNELS = (
    "color_embed",
    "color_finish",
    "color_finish_gradient",
    "color_readout",
    "color_readout_gradient",
)
# These depend on whether the blocks have attention scores.
HIP_BLOCKS = ("color_block", "color_block_gradient", "color_policy")


def hip_kernels(uniform=False):
    """Register the kernels of rocm/colors.hip if rocm/run.sh built them.

    COLORS_HIP names one library or two, like COLORS_CUDA below."""
    return _hip_libraries().get(uniform)


@cache
def _hip_libraries():
    paths = os.environ.get("COLORS_HIP")
    if not paths or jax.default_backend() != "gpu":
        return {}
    libraries = {}
    for library in map(ctypes.CDLL, paths.split(":")):
        uniform = bool(library.color_uniform())
        names = {f"{name}_{int(uniform)}": name for name in HIP_BLOCKS}
        if not libraries:
            names |= {name: name for name in HIP_KERNELS}
        for target, name in names.items():
            capsule = jax.ffi.pycapsule(getattr(library, name))
            jax.ffi.register_ffi_target(target, capsule, platform="ROCM")
        libraries[uniform] = library
    return libraries


@cache
def cuda_library(uniform=False):
    """Register the kernels of cuda/colors.cu for networks with or without attention scores.

    COLORS_CUDA names one library, or two separated by a colon: only the actor drops the
    scores under color_uniform, so training that ablation needs both kinds."""
    paths = os.environ.get("COLORS_CUDA")
    if not paths or jax.default_backend() != "gpu":
        return None
    for library in map(ctypes.CDLL, paths.split(":")):
        if bool(library.color_uniform()) != uniform:
            continue
        for name in ("color_forward", "color_backward"):
            target = jax.ffi.pycapsule(getattr(library, name))
            jax.ffi.register_ffi_target(f"{name}_{int(uniform)}", target, platform="CUDA")
        for name in ("color_bytes", "color_work_bytes"):
            getattr(library, name).restype = ctypes.c_int64
        return library
    return None


def _flat(w):
    """Weights as one FP32 row: embedding, head, then the four matrices of each block."""
    parts = [w["embed"], w["head"]]
    for i in range(len(w) - 2):
        parts += [w[f"block{i}"][name] for name in ("qkv", "out", "up", "down")]
    return jnp.concatenate([x.astype(jnp.float32).reshape(-1) for x in parts])


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def cuda_net(w, obs, critic, uniform=False):
    """Logits [b, 96] or values [b, 1] of the whole network."""
    return _cuda_forward(w, obs, critic, uniform, keep=False)[0]


def _cuda_forward(w, obs, critic, uniform, keep=True):
    depth, n = len(w) - 2, len(obs)
    size = cuda_library(uniform).color_bytes(n, critic, keep, depth)
    out = (
        jax.ShapeDtypeStruct((n, 1 if critic else 96), jnp.float32),
        jax.ShapeDtypeStruct((size // 2,), jnp.bfloat16),
    )
    result, saved = jax.ffi.ffi_call(f"color_forward_{int(uniform)}", out)(
        obs, _flat(w), critic=critic, keep=keep, depth=np.int32(depth)
    )
    return result, (w, obs, saved)


def _cuda_backward(critic, uniform, saved, g):
    w, obs, state = saved
    depth = len(w) - 2
    flat = jax.eval_shape(_flat, w)
    size = cuda_library(uniform).color_work_bytes(len(obs), critic, depth)
    out = (flat, jax.ShapeDtypeStruct((size // 2,), jnp.bfloat16))
    grads, _ = jax.ffi.ffi_call(f"color_backward_{int(uniform)}", out)(
        obs, _flat(w), state, g, critic=critic, depth=np.int32(depth)
    )
    at, parts = 0, {}

    def take(like):
        nonlocal at
        part = grads[at : at + like.size].reshape(like.shape).astype(like.dtype)
        at += like.size
        return part

    parts["embed"], parts["head"] = take(w["embed"]), take(w["head"])
    for i in range(depth):
        names = ("qkv", "out", "up", "down")
        parts[f"block{i}"] = {name: take(w[f"block{i}"][name]) for name in names}
    return parts, None


cuda_net.defvjp(_cuda_forward, _cuda_backward)


def _hip(name, shapes, *args):
    """BF16 results, except for negative widths, which mean FP32."""
    out = tuple(
        jax.ShapeDtypeStruct((n, abs(m)), jnp.bfloat16 if m > 0 else jnp.float32) for n, m in shapes
    )
    return jax.ffi.ffi_call(name, out)(*args)


def pack(w):
    """Weights in the order the kernels read them: chunks of 128 inputs, then groups of 8
    outputs, then pairs of inputs."""

    def chunk(part):
        n, m = part.shape
        return part.reshape(n // 2, 2, m // 8, 8).transpose(2, 0, 3, 1).reshape(-1)

    parts = [chunk(w[i : i + 128]) for i in range(0, len(w), 128)]
    return jnp.concatenate(parts).reshape(w.shape)


def _pack_all(w):
    return [pack(w[name]) for name in ("qkv", "out", "up", "down")]


def _packed_transposes(w):
    return [pack(w[name].T) for name in ("qkv", "out", "up", "down")]


def _outer(a, b):
    """``a.T @ b`` for many rows. Rocblas takes half the time for 16 partial FP32 sums."""
    parts = 16 if len(a) % 16 == 0 else 1
    a, b = (x.reshape(parts, -1, x.shape[1]) for x in (a, b))
    out = jnp.einsum("pni,pnj->pij", a, b, preferred_element_type=jnp.float32)
    return out.sum(0).astype(a.dtype)


@jax.custom_vjp
def embed(w, obs):
    return _embed_forward(w, obs)[0]


def _embed_forward(w, obs):
    n = TOKENS * len(obs)
    x, h = _hip("color_embed", ((n, INPUTS), (n, w.shape[1])), obs, pack(w))
    return h, x


embed.defvjp(_embed_forward, lambda x, dh: (_outer(x, dh), None))


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def transform(w, h, uniform=False):
    """One pre-norm block."""
    return _transform_forward(w, h, uniform)[0]


def _transform_forward(w, h, uniform):
    n, d = h.shape
    shapes = [(n, m) for m in (d, 3 * d, d, d, 2 * d, -32, d)]
    *saved, out = _hip(f"color_block_{int(uniform)}", shapes, h, *_pack_all(w))
    return out, (w, saved)


def _transform_backward(uniform, saved, g):
    w, (a, qkv, context, b, z, note) = saved
    n, d = g.shape
    shapes = [(n, m) for m in (3 * d, d, 2 * d, d, -24, d)]
    dqkv, mid, hidden, _, _, dh = _hip(
        f"color_block_gradient_{int(uniform)}",
        shapes,
        g,
        *_packed_transposes(w),
        a,
        qkv,
        b,
        z,
        note,
    )
    grads = {
        "qkv": _outer(a, dqkv),
        "out": _outer(context, mid),
        "up": _outer(b, hidden),
        "down": _outer(z, g),
    }
    return grads, dh


transform.defvjp(_transform_forward, _transform_backward)


@jax.custom_vjp
def finish(w, h, obs):
    """Final normalization, token outputs and logits."""
    return _finish_forward(w, h, obs)[0]


def _finish_forward(w, h, obs):
    n = len(h)
    x, scale, out = _hip("color_finish", (h.shape, (n, -1), (n, OUTPUTS)), h, pack(w))
    (logits,) = _hip("color_readout", ((len(obs), -96),), obs, out)
    return logits, (w, obs, x, scale, out)


def _finish_backward(saved, g):
    w, obs, x, scale, out = saved
    (dout,) = _hip("color_readout_gradient", (out.shape,), obs, out, g)
    _, dh = _hip("color_finish_gradient", (x.shape, x.shape), dout, pack(w.T), x, scale)
    return _outer(x, dout), dh, None


finish.defvjp(_finish_forward, _finish_backward)


def _serves(library, shape, dtype):
    """Whether these kernels compute this network. A library has attention scores or none."""
    size = (shape.width, shape.head, shape.ffn)
    if library is None or dtype != jnp.bfloat16 or size != (128, 32, 2) or shape.depth > 8:
        return False
    return bool(library.color_uniform()) == shape.uniform


def fused(shape, dtype):
    """Whether the Radeon kernels support this actor here."""
    return _serves(hip_kernels(shape.uniform), shape, dtype)


def logits(weights, obs, shape=Shape(), dtype=jnp.float32, hip=None):
    """FP32 policy logits [b, 96] for [b, 501] views.

    ``hip`` selects the fused Radeon kernels, by default when available.
    """
    if hip is None and _serves(cuda_library(shape.uniform), shape, dtype):
        return cuda_net(weights, obs.astype(dtype), False, shape.uniform)
    w = jax.tree_util.tree_map(lambda x: x.astype(dtype), weights)
    obs = obs.astype(dtype)
    if not (fused(shape, dtype) if hip is None else hip):
        return generic_logits(w, obs, shape)
    h = embed(w["embed"], obs)
    for i in range(shape.depth):
        h = transform(w[f"block{i}"], h, shape.uniform)
    return finish(w["head"], h, obs)


def init_critic(key, shape=Shape(), readout="mean"):
    first, last, blocks = jax.random.split(key, 3)
    embed_scale = (CRITIC_INPUTS / 16) ** 0.5 * CRITIC_INPUTS**-0.5
    weights = init_weights(blocks, shape)
    weights["embed"] = embed_scale * jax.random.normal(first, (CRITIC_INPUTS, shape.width))
    # Start with values near zero. Large first errors left the actor with random advantages.
    weights["head"] = 0.1 * shape.width**-0.5 * jax.random.normal(last, (shape.width, 1))
    if readout == "pool":
        first, last = jax.random.split(last)
        weights["mix"] = (2 / (3 * shape.width)) ** 0.5 * jax.random.normal(
            first, (3 * shape.width, POOL)
        )
        weights["head"] = 0.1 * POOL**-0.5 * jax.random.normal(last, (POOL, 1))
    return weights


def critic_tokens(obs):
    """Actor token rows plus where the hidden cards of each color really are."""
    b = len(obs)
    hidden = jnp.pad(obs[:, VIEW:].reshape(b, N_COLORS, 36), ((0, 0), (0, 1), (0, 0)))
    return jnp.concatenate([tokens(obs[:, :VIEW]), hidden.reshape(TOKENS * b, 36)], axis=1)


def critic_value(weights, obs, shape=Shape(), dtype=jnp.float32, hip=None, readout="mean"):
    """FP32 values [b] for [b, 681] critic views: the mean of one score per token, or with
    ``pool`` an MLP over the global token and the mean and maximum of the colors."""
    if len(obs) > CRITIC_CHUNK:
        # On the Radeon, values were wrong from 2**19 token rows (87,381 positions) on.
        parts = [obs[i : i + CRITIC_CHUNK] for i in range(0, len(obs), CRITIC_CHUNK)]
        return jnp.concatenate(
            [critic_value(weights, x, shape, dtype, hip, readout) for x in parts]
        )
    if hip is None and readout == "mean" and _serves(cuda_library(shape.uniform), shape, dtype):
        return cuda_net(weights, obs.astype(dtype), True, shape.uniform)[:, 0]
    w = jax.tree_util.tree_map(lambda x: x.astype(dtype), weights)
    use_hip = fused(shape, dtype) if hip is None else hip
    h = critic_tokens(obs.astype(dtype)) @ w["embed"]
    for i in range(shape.depth):
        block = w[f"block{i}"]
        h = transform(block, h, shape.uniform) if use_hip else generic_block(block, h, shape)
    x = _norm(h.astype(jnp.float32))
    if readout == "pool":
        x = x.reshape(-1, TOKENS, shape.width)
        color = x[:, :N_COLORS]
        x = jnp.concatenate([x[:, N_COLORS], color.mean(1), color.max(1)], axis=1)
        x = jax.nn.relu(x @ w["mix"].astype(jnp.float32))
        return (x @ w["head"].astype(jnp.float32))[:, 0]
    return (x @ w["head"].astype(jnp.float32)).reshape(-1, TOKENS).mean(1)


def make_policy(weights, shape=Shape(), dtype=jnp.float32):
    """Policy with fixed weights for rollouts: a function from views to logits. Its fused
    kernel suits small batches and returns exactly what ``logits`` does."""
    if not fused(shape, dtype) or shape.depth > 8:
        return lambda obs: logits(weights, obs, shape, dtype)
    w = jax.tree_util.tree_map(lambda x: x.astype(dtype), weights)
    parts = [pack(w["embed"]), pack(w["head"])]
    for i in range(shape.depth):
        parts += _pack_all(w[f"block{i}"])
    packed = jnp.concatenate([part.reshape(1, -1) for part in parts], axis=1)

    def policy(obs):
        out = jax.ShapeDtypeStruct((len(obs), 96), jnp.float32)
        return jax.ffi.ffi_call(f"color_policy_{int(shape.uniform)}", out)(
            obs.astype(dtype), packed, depth=np.int32(shape.depth)
        )

    return policy
