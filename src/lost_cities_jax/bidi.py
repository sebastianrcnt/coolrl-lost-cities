"""Bidirectional card transformer: native checkpoint evaluation and JAX training."""

import ctypes
import os
import struct
from functools import cache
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


HAND = 8
INPUT_DIM = 66
"""Training input: the location of each card, then six global features."""


def inputs(obs, carry, who):
    """Compress one view per row into the training input.

    ``carry`` holds the prior-round totals, which replace the running lead that
    the full observation reports.
    """
    # The channels are one-hot, so a weighted sum finds the location without a sort-like reduction.
    onehot = obs[..., :420].reshape((*obs.shape[:-1], 60, 7))
    locations = (onehot.astype(jnp.float32) * jnp.arange(7.0)).sum(-1)
    i = jnp.arange(len(who))
    previous = jnp.clip((carry[i, who] - carry[i, 1 - who]) / 75.0, -2.0, 2.0)
    return jnp.concatenate(
        [
            locations.astype(obs.dtype),
            obs[..., jnp.array([420, 422])],
            previous[:, None].astype(obs.dtype),
            obs[..., 464:467],
        ],
        axis=-1,
    )


def init_weights(key, shape):
    """Same scales as the native trainer, in the native parameter order."""
    d, ff = shape.width, shape.ff
    block = [jnp.full(4 * d * d + d * ff, d**-0.5), jnp.full(ff * d, ff**-0.5)]
    scale = jnp.concatenate(
        [jnp.ones(426 * d), *(block * shape.depth), jnp.full(12 * d, 0.1 * d**-0.5)]
    )
    return scale.astype(jnp.float32) * jax.random.normal(key, scale.shape)


def _pair(q, k):
    """[b, q, h, c] and [b, k, h, c] to inner products [b, q, h, k] in FP32."""
    if q.shape[1] > HAND:  # every token asks, which is too much to expand
        return jnp.einsum("bqhc,bkhc->bqhk", q, k, preferred_element_type=jnp.float32)
    k = k.astype(jnp.float32).swapaxes(1, 2)
    return (q.astype(jnp.float32)[:, :, :, None] * k[:, None]).sum(-1)


def _pull(p, v):
    """[b, q, h, k] weights over [b, k, h, c] values, to [b, q, h, c]."""
    return jnp.einsum("bqhk,bhkc->bqhc", p, v.swapaxes(1, 2))


def _push(p, x):
    """Transpose of ``_pull``: spread [b, q, h, c] back over the [b, k, h, c] tokens."""
    if x.shape[1] > HAND:
        return jnp.einsum("bqhk,bqhc->bkhc", p, x)
    p32 = p.astype(jnp.float32).swapaxes(2, 3)[..., None]
    x32 = x.astype(jnp.float32)[:, :, None]
    return sum(p32[:, i] * x32[:, i] for i in range(x.shape[1])).astype(x.dtype)


def _attention(q, k, v):
    p = jax.nn.softmax(_pair(q, k) * 0.25, axis=-1).astype(q.dtype)
    return _pull(p, v), p


@jax.custom_vjp
def attend(q, k, v):
    """Attention with 16-wide heads over [b, tokens, heads, 16] arrays.

    Autodiff would transpose these arrays into layouts where thousands of tiny
    matrix products run up to ten times slower on Radeon. The products with 8
    hand queries are therefore written out as single elementwise kernels.
    """
    return _attention(q, k, v)[0]


def _attend_forward(q, k, v):
    out, p = _attention(q, k, v)
    return out, (q, k, v, p)


def _attend_backward(saved, g):
    q, k, v, p = saved
    a = _pair(g, v)
    p32 = p.astype(jnp.float32)
    ds = (0.25 * p32 * (a - (p32 * a).sum(-1, keepdims=True))).astype(q.dtype)
    return _pull(ds, k), _push(ds, q), _push(p, g)


attend.defvjp(_attend_forward, _attend_backward)


HIP_KERNELS = (
    "table_forward",
    "table_backward",
    "dense_forward",
    "dense_backward",
    "project_forward",
    "project_gradient",
    "mix_forward",
    "mix_gradient",
    "outer_product",
    "policy_forward",
)


@cache
def hip_kernels():
    """Register the kernels of rocm/attention.hip if rocm/run.sh built them."""
    path = os.environ.get("BIDI_HIP")
    if not path or jax.default_backend() != "gpu":
        return False
    library = ctypes.CDLL(path)
    for name in HIP_KERNELS:
        target = jax.ffi.pycapsule(getattr(library, name))
        jax.ffi.register_ffi_target(f"bidi_{name}", target, platform="ROCM")
    return True


def _hip(name, shapes, *args):
    out = tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in shapes)
    return jax.ffi.ffi_call(f"bidi_{name}", out)(*args)


def _saved(q):
    """Hand queries keep their attention weights. The kernel for all tokens recomputes them."""
    return (len(q), 4, HAND, 64) if q.shape[1] == HAND else (1, 1, 1, 1)


@jax.custom_vjp
def attend_table(q, table, extra, locations):
    """``attend`` in the first block: [b, q, 64] queries over [420, 128] projected card
    tokens, chosen by [b, 60] locations, and one [b, 128] global token per row."""
    return _attend_table_forward(q, table, extra, locations)[0]


def _attend_table_forward(q, table, extra, locations):
    out, p = _hip("table_forward", (q.shape, _saved(q)), q, table, extra, locations)
    return out, (q, table, extra, locations, p)


def _attend_table_backward(saved, g):
    q, table, extra, locations, p = saved
    shapes = (q.shape, (60, *extra.shape), extra.shape)
    dq, tokens, dextra = _hip("table_backward", shapes, q, table, extra, locations, p, g)
    where = (locations.T[:, :, None] == jnp.arange(7)).astype(g.dtype)
    dtable = jnp.einsum("cbl,cbm->clm", where, tokens).reshape(table.shape)
    return dq, dtable, dextra, None


attend_table.defvjp(_attend_table_forward, _attend_table_backward)


@jax.custom_vjp
def attend_dense(q, kv):
    """``attend`` in later blocks: [b, q, 64] queries over [b, 61, 128] keys and values."""
    return _attend_dense_forward(q, kv)[0]


def _attend_dense_forward(q, kv):
    out, p = _hip("dense_forward", (q.shape, _saved(q)), q, kv)
    return out, (q, kv, p)


def _attend_dense_backward(saved, g):
    q, kv, p = saved
    return _hip("dense_backward", (q.shape, kv.shape), q, kv, p, g)


attend_dense.defvjp(_attend_dense_forward, _attend_dense_backward)


def _outer(a, b):
    """``a.T @ b`` for many rows, summed in a fixed order."""
    parts = max(1, min(1024, len(a) // 32))
    out = jax.ShapeDtypeStruct((parts, a.shape[1], b.shape[1]), jnp.float32)
    return jax.ffi.ffi_call("bidi_outer_product", out)(a, b).sum(0).astype(a.dtype)


@jax.custom_vjp
def project(h, wqkv):
    """Queries [n, 64] and keys with values [n, 128] of normalized rows."""
    n, d = h.shape
    return _hip("project_forward", ((n, d), (n, 2 * d)), h, wqkv.T)


def _project_backward(saved, g):
    h, wqkv = saved
    a, dh = _hip("project_gradient", (h.shape, h.shape), h, wqkv, *g)
    return dh, jnp.concatenate((_outer(a, g[0]), _outer(a, g[1])), axis=1)


project.defvjp(lambda h, w: (project(h, w), (h, w)), _project_backward)


@jax.custom_vjp
def mix(h, context, wo, up, down):
    """The rest of a pre-norm block: h += context wo, then h += relu(norm(h) up) down."""
    return _hip("mix_forward", (h.shape,), h, context, wo.T, up.T, down.T)[0]


def _mix_backward(saved, g):
    h, context, wo, up, down = saved
    weights = (wo.T, up.T, down.T, wo, up, down)
    dh, dcontext, b, hidden, z = _hip("mix_gradient", (h.shape,) * 5, h, context, *weights, g)
    return dh, dcontext, _outer(context, dh), _outer(b, hidden), _outer(z, g)


mix.defvjp(lambda *a: (mix(*a), a), _mix_backward)


@jax.custom_vjp
def readout(h, w):
    """FP32 logits from BF16 inputs. Gradients enter the backward products in BF16."""
    return jnp.einsum("nd,dm->nm", h, w, preferred_element_type=jnp.float32)


def _readout_forward(h, w):
    return readout(h, w), (h, w)


def _readout_backward(saved, g):
    h, w = saved
    g = g.astype(h.dtype)
    return g @ w.T, h.T @ g


readout.defvjp(_readout_forward, _readout_backward)


def _norm(v):
    v32 = v.astype(jnp.float32)
    return (v32 * jax.lax.rsqrt(jnp.mean(v32**2, -1, keepdims=True) + 1e-5)).astype(v.dtype)


class Prepared(NamedTuple):
    """Everything in the actor that does not depend on the position."""

    table: jax.Array  # [60, 7, d] embedding of each card at each location
    tokens: jax.Array  # [60, 7, 3d] their queries, keys and values in the first block
    globals: jax.Array
    blocks: tuple
    head: jax.Array


def prepare(w, shape=Shape(), dtype=jnp.float32):
    """Split the weights and project the card table. Rollouts reuse it on every ply."""
    if shape.repeat != 1 or shape.mix != 0:
        raise ValueError("Training supports learned attention without repeated blocks")
    d, ff = shape.width, shape.ff
    w = w.astype(dtype)
    blocks = []
    for i in range(shape.depth):
        parts = jnp.split(
            w[426 * d + i * shape.slab :][: shape.slab], [3 * d * d, 4 * d * d, 4 * d * d + d * ff]
        )
        sizes = ((d, 3 * d), (d, d), (d, ff), (ff, d))
        blocks.append(tuple(part.reshape(size) for part, size in zip(parts, sizes, strict=True)))
    table = w[: 420 * d].reshape(420, d)
    tokens = (_norm(table) if shape.norm else table) @ blocks[0][0]
    return Prepared(
        table.reshape(60, 7, d),
        tokens.reshape(60, 7, 3 * d),
        w[420 * d : 426 * d].reshape(6, d),
        tuple(blocks),
        w[-12 * d :].reshape(d, 12),
    )


def train_logits(w, x, shape=Shape(), dtype=jnp.float32, hip=None):
    """Policy logits for ``inputs`` rows, equal to ``logits`` up to rounding."""
    return prepared_logits(prepare(w, shape, dtype), x, shape, hip)


def prepared_logits(net, x, shape=Shape(), hip=None):
    """Card tokens entering the first block are rows of a 420-row table, so that
    block projects the table once and looks the results up. The lookups are
    products with one-hot rows: their gradients then sum in a fixed order,
    unlike a scatter, and training stays reproducible.

    ``hip`` selects the hand-written Radeon attention, by default when available.
    """
    dtype, d, mode = net.table.dtype, shape.width, shape.norm
    b, heads = len(x), d // 16
    if hip is None:
        hip = dtype == jnp.bfloat16 and d == 64 and hip_kernels()
    fused = hip and mode and shape.ff == d
    locations = x[:, :60].astype(jnp.int32)
    where = (locations[:, :, None] == jnp.arange(7)).astype(dtype)
    held = locations == 0
    # Row s of a hand marks the card in sorted slot s.
    earlier = jnp.arange(60)[:, None] > jnp.arange(60)
    slot = (held[:, None] & earlier).sum(-1)
    pick = (held[:, None, :] & (slot[:, None, :] == jnp.arange(HAND)[:, None])).astype(dtype)

    def lookup(table):  # [60, 7, m] -> [b, 60, m]
        return jnp.einsum("bcl,clm->bcm", where, table)

    def from_hand(table):  # [60, m] -> [b, 8, m]
        return (pick.reshape(-1, 60) @ table).reshape(b, HAND, -1)

    def split(v):  # [b, n, d] -> [b, n, heads, 16]
        return v.reshape(b, -1, heads, 16)

    tokens = net.tokens
    glob = x[:, 60:].astype(dtype) @ net.globals
    h = None
    for i, (wqkv, wo, up, down) in enumerate(net.blocks):
        first, last = i == 0, i == shape.depth - 1
        if first:
            extra = ((_norm(glob) if mode else glob) @ wqkv)[:, None]
            if not hip:
                kv = jnp.concatenate((lookup(tokens[..., d:]), extra[..., d:]), axis=1)
            if last:
                h, q = from_hand(net.table[:, 0]), from_hand(tokens[:, 0, :d])
            else:
                h = jnp.concatenate((lookup(net.table), glob[:, None]), axis=1)
                q = jnp.concatenate((lookup(tokens[..., :d]), extra[..., :d]), axis=1)
        elif fused:
            q, kv = project(h.reshape(-1, d), wqkv)
            q, kv = q.reshape(b, 61, d), kv.reshape(b, 61, 2 * d)
            if last:
                h, q = pick @ h[:, :60], pick @ q[:, :60]
        else:
            a = _norm(h) if mode else h
            kv = (a.reshape(-1, d) @ wqkv[:, d:]).reshape(b, 61, 2 * d)
            if last:
                h, a = pick @ h[:, :60], pick @ a[:, :60]
            q = (a.reshape(-1, d) @ wqkv[:, :d]).reshape(b, -1, d)
        if hip and first:
            rows = tokens[..., d:].reshape(420, 2 * d)
            context = attend_table(q, rows, extra[:, 0, d:], locations.astype(jnp.int8))
        elif hip:
            context = attend_dense(q, kv)
        else:
            context = attend(split(q), split(kv[..., :d]), split(kv[..., d:]))
        if fused:
            h = mix(h.reshape(-1, d), context.reshape(-1, d), wo, up, down).reshape(b, -1, d)
            continue
        h = h.reshape(-1, d) + context.reshape(-1, d) @ wo
        if not mode:
            h = _norm(h)
        h = h + jax.nn.relu((_norm(h) if mode else h) @ up) @ down
        if not mode:
            h = _norm(h)
        h = h.reshape(b, -1, d)
    if mode == 2:
        h = _norm(h)
    return readout(h.reshape(-1, d), net.head).reshape(b, 96)


def make_policy(w, shape=Shape(), dtype=jnp.float32):
    """Policy with fixed weights for rollouts: a function from ``inputs`` rows to logits."""
    net = prepare(w, shape, dtype)
    plain = dtype != jnp.bfloat16 or shape[:4] != (1, 1, 64, 64) or not hip_kernels()
    if plain:
        return lambda x: prepared_logits(net, x, shape)
    wqkv, wo, up, down = net.blocks[0]
    matrices = [m.T for m in (net.globals, wqkv, wo, up, down, net.head)]
    hand, tokens = net.table[:, 0], net.tokens.reshape(420, -1)

    def policy(x):
        out = jax.ShapeDtypeStruct((len(x), 96), jnp.float32)
        call = jax.ffi.ffi_call("bidi_policy_forward", out)
        locations = x[:, :60].astype(jnp.int8)
        return call(locations, x[:, 60:], hand, tokens, *matrices, norm=np.int32(shape.norm))

    return policy
