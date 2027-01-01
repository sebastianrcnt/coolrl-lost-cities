"""Compare values and gradients of the color kernels and the generic BF16 code with FP32.

Run with COLORS_CUDA set to a library that colors.sh builds, or through rocm/run.sh.
"""

import jax
import jax.numpy as jnp

from lost_cities_jax import colors
from lost_cities_jax.match import match_legal_action_mask, match_reset, match_step
from lost_cities_jax.match_obs import match_critic_observation

VARIANTS = {
    "fused": (jnp.bfloat16, None),
    "bf16": (jnp.bfloat16, False),
    "fp32": (jnp.float32, False),
}


@jax.jit
def positions(key):
    """Critic views after 30 random plies."""

    def ply(env, key):
        legal = jax.vmap(match_legal_action_mask)(env)
        action = jax.random.categorical(key, jnp.where(legal, 0.0, -jnp.inf))
        out = jax.vmap(match_step)(env, action)
        return (out[0] if type(out) is tuple else out), None

    env = jax.vmap(match_reset)(jax.random.split(key, 4096))
    env = jax.lax.scan(ply, env, jax.random.split(key, 30))[0]
    return jax.vmap(match_critic_observation)(env, env.round.to_move.astype(jnp.int32))


def library():
    return (
        colors.cuda_library(False)
        or colors.cuda_library(True)
        or colors.hip_kernels()
        or colors.hip_kernels(True)
    )


def error(a, b):
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def compare(views, critic, uniform):
    n = len(views)
    shape = colors.Shape(uniform=uniform)
    if critic:
        weights, run = colors.init_critic(jax.random.PRNGKey(4)), colors.critic_value
        target = jax.random.normal(jax.random.PRNGKey(5), (n,))
    else:
        weights, run = colors.init_weights(jax.random.PRNGKey(4)), colors.logits
        weights["head"] *= 5
        views = views[:, :501]
        target = jax.random.normal(jax.random.PRNGKey(5), (n, 96))

    def loss(w, views, dtype, hip):
        out = run(w, views.astype(dtype), shape, dtype=dtype, hip=hip)
        return (out * target).sum(), out

    grad = jax.jit(jax.value_and_grad(loss, has_aux=True), static_argnums=(2, 3))
    results = {}
    for name, (dtype, hip) in VARIANTS.items():
        (_, out), grads = grad(weights, views, dtype, hip)
        leaves = jax.tree_util.tree_flatten_with_path(grads)[0]
        results[name] = {"output": out} | {jax.tree_util.keystr(k): x for k, x in leaves}
    print("critic" if critic else "actor", n, "uniform" if uniform else "attention")
    for key, exact in results["fp32"].items():
        if not exact.any():  # queries and keys without scores
            continue
        fused, bf16 = (error(results[name][key], exact) for name in ("fused", "bf16"))
        print(f"  {key:20} fused {fused:.4f}  bf16 {bf16:.4f}")
        assert fused < 1.3 * bf16 + 0.002, key


if __name__ == "__main__":
    assert library(), "set COLORS_CUDA"
    views = positions(jax.random.PRNGKey(0))
    for uniform in (False, True):
        if not (colors.cuda_library(uniform) or colors.hip_kernels(uniform)):
            continue
        for critic in (False, True):
            for n in (4096, 1003):
                compare(views[:n], critic, uniform)
