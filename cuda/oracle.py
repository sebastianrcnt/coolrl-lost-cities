"""Generate a complete match trace for the native CUDA differential test."""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.match import match_legal_action_mask, match_reset_from, match_step
from lost_cities_jax.match_obs import match_critic_observation


@jax.jit
def inspect(state):
    views = jax.vmap(match_critic_observation, (None, 0))(state, jnp.arange(2))
    return match_legal_action_mask(state), views


def generate(path):
    rng = np.random.default_rng(42)
    decks = np.stack([rng.permutation(60) for _ in range(3)]).astype(np.int32)
    coins = rng.integers(2, size=3, dtype=np.int32)
    state = match_reset_from(decks, coins)
    step = jax.jit(match_step)
    with open(path, "wb") as out:
        decks.tofile(out)
        coins.tofile(out)
        while not bool(state.done):
            mask, views = inspect(state)
            action = rng.choice(np.flatnonzero(mask))
            np.array([action], np.int32).tofile(out)
            np.asarray(mask, np.uint8).tofile(out)
            np.asarray(views, np.float32).tofile(out)
            state, reward, _ = step(state, np.int32(action))
        np.array([reward[0] - reward[1]], np.int32).tofile(out)


if __name__ == "__main__":
    generate(sys.argv[1])
