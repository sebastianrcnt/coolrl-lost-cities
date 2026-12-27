"""A trainable opening prior encoded entirely in the initial MLP weights."""

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    HAND_SIZE,
    N_COLORS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
)


def opening_init(params, penalty):
    """Use the same subnetwork in every arm. Only eight groups of output weights differ.

    Each sorted hand slot belongs to the first color whose cumulative count
    exceeds the slot index. Channels 0 and 1 of each card are hand and board.
    """
    result = jax.tree.map(lambda v: np.array(v, copy=True), params)
    layers = [result["params"][f"Dense_{i}"] for i in range(4)]
    size = (N_COLORS - 1) * HAND_SIZE
    if (
        "Dense_7" not in result["params"]
        or "Dense_8" in result["params"]
        or layers[0]["bias"].size < size + N_COLORS
    ):
        raise ValueError("Requires Borealis with three hidden layers of at least 40 units")
    for i, n in enumerate((size + N_COLORS, N_COLORS * HAND_SIZE, HAND_SIZE)):
        layers[i]["kernel"][:, :n] = 0
        layers[i]["bias"][:n] = 0
        layers[i + 1]["kernel"][:n, :] = 0
    a, b, c, out = layers
    for color in range(N_COLORS):
        start = color * CARDS_PER_COLOR
        stop = start + CARDS_PER_COLOR
        a["kernel"][start * 7 + 1 : stop * 7 : 7, size + color] = 1
        for slot in range(HAND_SIZE):
            j = color * HAND_SIZE + slot
            if color < N_COLORS - 1:
                a["kernel"][: stop * 7 : 7, j] = 1
                a["bias"][j] = -slot
            # ReLU(count-slot) - ReLU(count-slot-1) is the cumulative indicator.
            # The last threshold (slot 8) is identically zero.
            for boundary, sign in ((color, 1), (color - 1, -1)):
                if boundary < 0:
                    continue
                if boundary == N_COLORS - 1:
                    b["bias"][j] += sign
                    continue
                k = boundary * HAND_SIZE + slot
                b["kernel"][k, j] += sign
                if slot + 1 < HAND_SIZE:
                    b["kernel"][k + 1, j] -= sign
            b["kernel"][size + color, j] = -1
            c["kernel"][j, slot] = 1
    for slot in range(HAND_SIZE):
        start = slot * N_DRAW_SOURCES * N_PLACE_TYPES
        out["kernel"][slot, start : start + N_DRAW_SOURCES] = -penalty
    return jax.tree.map(jnp.asarray, result)
