"""On-policy R-NaD. See archive/2026-12-27-pre-docker/docs/plans/03-rnad.md."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from lost_cities_jax.match_ppo import make_match_rollout_fn
from lost_cities_jax.opponents import actor_weights, policy_logits
from lost_cities_jax.ppo import compute_gae, mask_logits, masked_mean

PERIOD = 8000
ETA = 0.02
EMA = 0.001


class References(NamedTuple):
    average: tuple
    recent: tuple
    older: tuple


def rotate(refs, actor, step):
    average = optax.incremental_update(actor, refs.average, EMA)
    recent, older = jax.lax.cond(
        step % PERIOD == 0,
        lambda: (average, refs.recent),
        lambda: (refs.recent, refs.older),
    )
    return References(average, recent, older)


def signed_bonus(expected, acting):
    """Only the mover's regularizer counts. The other seat receives its negative."""
    own = jnp.where(acting, expected, 0.0)
    return own - jnp.roll(own, own.shape[1] // 2, axis=1)


def nerd(logits, legal, probs, q):
    """Return one NeuRD surrogate loss per state. Center over legal actions only."""
    center = jnp.where(legal, logits, 0).sum(-1, keepdims=True) / legal.sum(-1, keepdims=True)
    relative = jnp.where(legal, logits - center, 0)
    force = jnp.clip(q - (probs * q).sum(-1, keepdims=True), -10000, 10000)
    allowed = jnp.where(force > 0, relative < 2, relative > -2)
    return -(relative * jax.lax.stop_gradient(jnp.where(allowed, force, 0))).sum(-1)


def make_iteration(cfg, repeats=16, *, compact=False):
    rollout = make_match_rollout_fn(cfg)

    def loss(params, state, refs, tr, last):
        # The rollout stacks seat 0 and seat 1 along the batch dimension.
        # Each live game has exactly one mover, but both seats train the critic.
        batch = cfg.ppo.batch_games
        left = tr.actor_mask[:, :batch]

        def movers(x):
            if not compact:
                return x
            mask = left[..., None] if x.ndim == 3 else left
            return jnp.where(mask, x[:, :batch], x[:, batch:])

        obs = movers(tr.obs)
        logits, value = state.apply_fn(params, obs, tr.critic_obs)
        legal = movers(tr.legal_mask)
        logp = jax.nn.log_softmax(mask_logits(logits, legal))
        probs = jnp.exp(logp)
        alpha = jnp.minimum(2.0 * (state.step % PERIOD) / PERIOD, 1.0)

        def reference(net):
            return jax.nn.log_softmax(policy_logits(net, obs, legal))

        ref = alpha * reference(refs.recent) + (1 - alpha) * reference(refs.older)
        bonus = jnp.where(legal, ETA * (ref - logp), 0)
        expected = (probs * bonus).sum(-1)
        both = jnp.concatenate([expected, expected], axis=1) if compact else expected
        adjustment = signed_bonus(both, tr.actor_mask)
        # Fresh trajectories, no replay. Unit importance ratios and lambda=1
        # reduce the trace to bootstrapped returns up to the next terminal.
        baseline = jax.lax.stop_gradient(value) if compact else tr.value
        adv, target = compute_gae(tr.reward + adjustment, baseline, tr.done, 1.0, 1.0, last)
        # Replace the current expected bonus with its exact per-action vector.
        # The baseline cancels when NeuRD centers Q under the policy.
        sampled = movers(adv - adjustment) * jnp.exp(-movers(tr.log_prob))
        q = bonus + jax.nn.one_hot(movers(tr.action), logits.shape[-1]) * sampled[..., None]
        actor = masked_mean(nerd(logits, legal, probs, q), movers(tr.actor_mask))
        critic = masked_mean((value - jax.lax.stop_gradient(target)) ** 2, tr.active)
        kl = masked_mean(-expected / ETA, movers(tr.actor_mask))
        return actor + cfg.ppo.value_coef * critic, (actor, critic, kl)

    def step(carry, _):
        state, refs, env, key = carry
        key, sub = jax.random.split(key)
        env, tr, last, stats = rollout(state, env, sub)
        (_, (actor, critic, kl)), grad = jax.value_and_grad(loss, has_aux=True)(
            state.params, state, refs, tr, last
        )
        state = state.apply_gradients(grads=grad)
        refs = rotate(refs, actor_weights(state.params), state.step)
        metrics = dict(
            actor=actor,
            critic=critic,
            log_ratio=kl,
            entropy=stats["entropy_mean"],
            actions=stats["learner_actions"],
            matches=stats["matches_completed"],
        )
        return (state, refs, env, key), metrics

    @jax.jit
    def iteration(carry):
        carry, metrics = jax.lax.scan(step, carry, None, length=repeats)
        return carry, {
            k: v.sum() if k in ("actions", "matches") else v.mean() for k, v in metrics.items()
        }

    return iteration
