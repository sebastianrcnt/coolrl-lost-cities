"""The prior changes only opening logits at initialization, with no rule in the rollout."""

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match import match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opening_init import opening_init
from lost_cities_jax.opponents import actor_weights, paired_bank, policy_logits
from lost_cities_jax.ppo import load_config
from lost_cities_jax.types import CARDS_PER_COLOR, N_DRAW_SOURCES, PLAY
from lost_cities_jax.match import match_legal_action_mask


def test_opening_prior_only_penalizes_first_plays():
    cfg = load_config("configs/borealis.yaml")
    state = create_match_train_state(cfg, jax.random.PRNGKey(5))
    control = opening_init(state.params, 0.0)
    reduced = opening_init(state.params, 3.5)
    for i in range(8):
        for k in ("kernel", "bias"):
            if (i, k) != (3, "kernel"):
                np.testing.assert_array_equal(
                    control["params"][f"Dense_{i}"][k], reduced["params"][f"Dense_{i}"][k]
                )
    env, _ = paired_bank(123, 32)

    @jax.jit
    def compare(s, key):
        mask = jax.vmap(match_legal_action_mask)(s)
        actor = s.round.to_move
        obs = jax.vmap(match_observation)(s, actor)
        a = policy_logits(actor_weights(control), obs, mask)
        b = policy_logits(actor_weights(reduced), obs, mask)
        colors = jax.vmap(current_hand_sorted)(s.round) // CARDS_PER_COLOR
        opened = s.round.col_len[jnp.arange(len(actor)), actor] > 0
        new = ~jnp.take_along_axis(opened, colors, axis=1)
        expected = mask.reshape(len(actor), -1, 2, N_DRAW_SOURCES)
        expected = expected & new[:, :, None, None] & (jnp.arange(2) == PLAY)[None, None, :, None]
        move = jax.random.categorical(key, a)
        return jax.vmap(match_step)(s, move)[0], a - b, expected.reshape(a.shape)

    for key in jax.random.split(jax.random.PRNGKey(18), 30):
        env, diff, expected = compare(env, key)
        np.testing.assert_allclose(diff, expected * 3.5, atol=1e-5)
