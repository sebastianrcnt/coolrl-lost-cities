"""Read the CUDA trainer's packed binary checkpoints for policy evaluation."""

import struct
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.bidi import SHAPE_HEADERS, MinimalActor, read_bidi
from lost_cities_jax.card_head import (
    RAW_CARD_DIM,
    RAW_CARD_WEIGHTS,
    CardActor,
    CardIdActor,
    CardInputActor,
    SplitCardActor,
)
from lost_cities_jax.deep_sets import SHAPES, SetsActor
from lost_cities_jax.match_obs import MATCH_CRITIC_OBS_DIM, MATCH_OBS_DIM
from lost_cities_jax.types import N_ACTIONS, N_CARDS, N_DRAW_SOURCES, N_PLACE_TYPES


def load_native(path: Path):
    """Read the packed FP32 state written by cuda/main.cu, without BF16 padding."""
    raw = path.read_bytes()
    card_input = raw.startswith(b"LCPPO00X")
    card_id = raw.startswith(b"LCPPO00I")
    split = raw.startswith(b"LCPPO00S")
    outputs = N_CARDS * N_PLACE_TYPES * N_DRAW_SOURCES if card_id else N_ACTIONS
    actor = (MATCH_OBS_DIM + (128 if card_input else 0), 512, 512, 512, outputs)
    critic = (MATCH_CRITIC_OBS_DIM, 512, 512, 512, 1)
    count = sum((a + 1) * b for dims in (actor, critic) for a, b in zip(dims, dims[1:]))
    sets = raw.startswith(b"LCPPO00E")
    if sets:
        count = sum((a + 1) * b for a, b in zip(critic, critic[1:]))
    base_count = count
    if raw.startswith(b"LCPPO00D") or raw[:4] in SHAPE_HEADERS:
        return read_bidi(raw, path)
    minimal = raw.startswith((b"LCPPO00B", b"LCPPO00P"))
    payload = 4 + 3 * count * 4
    header = struct.Struct("<8s8I")
    standard = raw.startswith(b"LCPPO002")
    if (standard or minimal or card_input or card_id or split or sets) and len(raw) >= header.size:
        _, params, games, turns, minibatch, epochs, game_bytes, _, rng_bytes = header.unpack_from(
            raw
        )
        if sets:
            if params - base_count not in SHAPES:
                raise ValueError(f"Incompatible native checkpoint for {path}")
            count = params
            payload = 4 + 3 * count * 4
        elif split or standard:
            sizes = (610,) if split else (0, 610, 1220, 1830, 4706, 8 * 610, RAW_CARD_WEIGHTS)
            if params - base_count not in sizes:
                raise ValueError(f"Incompatible native checkpoint for {path}")
            count = params
            payload = 4 + 3 * count * 4
        if (
            (params, games, turns, minibatch, epochs, game_bytes)
            != (count, 512, 256, 4096, 4, 1168)
            or not 0 < rng_bytes < 16384
            or len(raw) != header.size + payload + games * game_bytes + rng_bytes
        ):
            raise ValueError(f"Incompatible native checkpoint for {path}")
        raw = memoryview(raw)[header.size : header.size + payload]
    elif len(raw) != payload:
        raise ValueError(f"Unexpected native checkpoint size for {path}")
    step = int.from_bytes(raw[:4], "little", signed=True)
    state = np.frombuffer(raw, dtype="<f4", offset=4)
    if step < 0 or not np.isfinite(state).all():
        raise ValueError(f"Invalid step, parameters or Adam state in {path}")

    if sets:
        return SetsActor(jax.device_put(state[: count - base_count])), step

    # cuBLAS reads [out, in] column-major, equivalent to [in, out] row-major.
    offset = 0
    layers = []
    for width, out in zip(actor, actor[1:]):
        end = offset + width * out
        kernel = state[offset:end].reshape(width, out)
        layers.append((kernel, state[end : end + out]))
        offset = end + out
    net = tuple(layers)
    if card_id:
        return CardIdActor(jax.device_put(net)), step
    if card_input:
        return CardInputActor(jax.device_put(net)), step
    if minimal:
        return MinimalActor(jax.device_put(net)), step
    if count != base_count:
        # The context head is appended after the critic, before Adam states.
        card = state[base_count:count]
        if len(card) == 8 * 610:
            return jax.device_put(CardActor(net, {"slots": card.reshape(8, 610)})), step
        width = RAW_CARD_DIM if len(card) == RAW_CARD_WEIGHTS else 16
        hidden = width * 32
        out = hidden + 32
        actor_type = SplitCardActor if split else CardActor
        net = actor_type(
            net,
            {
                "shared": {"kernel": card[:hidden].reshape(width, 32), "bias": card[hidden:out]},
                "placement": {
                    "kernel": card[out : out + 64].reshape(32, 2),
                    "bias": card[out + 64 : out + 66],
                },
            },
        )
        if len(card) in (1220, 1830):
            net.head["expedition"] = card[610:1220]
            if len(card) == 1830:
                net.head["draw"] = card[1220:]
        if len(card) == 4706:
            net.head["qkv"] = card[610:-1024].reshape(32, 96)
            net.head["projection"] = card[-1024:].reshape(32, 32)
    return jax.device_put(net), step


def load_pure_critic(path: Path):
    """Critic of a Pure MLP checkpoint. It saw only the seat's public observation."""
    actor, _ = load_native(path)
    raw = path.read_bytes()
    if not isinstance(actor, MinimalActor) or not raw.startswith((b"LCPPO00B", b"LCPPO00P")):
        raise ValueError(f"Expected a Pure MLP checkpoint: {path}")
    # Header (8s8I), step, then the actor's parameters precede the critic's.
    offset = 44 + 4 * sum(kernel.size + bias.size for kernel, bias in actor.base)
    layers = []
    for width, out in zip((MATCH_CRITIC_OBS_DIM, 512, 512, 512), (512, 512, 512, 1), strict=True):
        values = np.frombuffer(raw, dtype="<f4", offset=offset, count=(width + 1) * out)
        layers.append((values[: width * out].reshape(width, out), values[width * out :]))
        offset += 4 * values.size
    return jax.device_put(tuple(layers))
