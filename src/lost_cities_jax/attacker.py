"""Train one PPO player against a frozen actor or a fixed heuristic."""

import jax
import jax.numpy as jnp

from lost_cities_jax.match import match_legal_action_mask, match_score, match_step
from lost_cities_jax.match_obs import match_critic_observation, match_observation
from lost_cities_jax.match_ppo import (
    MatchTransition,
    match_lead,
    match_ppo_update,
    reset_done_matches,
)
from lost_cities_jax.opponents import policy_logits
from lost_cities_jax.ppo import (
    action_log_prob,
    categorical_entropy,
    compute_gae,
    mask_logits,
    masked_mean,
)
from lost_cities_jax.types import N_DRAW_SOURCES, N_PLACE_TYPES, PLAY


def make_rollout(cfg, *, opponent=None):
    batch = cfg.ppo.batch_games
    if batch % 2:
        raise ValueError("Need even batch to allocate seats evenly")
    seats = jnp.arange(batch) % 2

    def views(env):
        return jax.vmap(match_observation)(env, seats), jax.vmap(match_critic_observation)(
            env, seats
        )

    def run(state, net, env, rng):
        def step(carry, _):
            env, key = carry
            key, act_key, reset_key, rival_key = jax.random.split(key, 4)
            obs, critic = views(env)
            legal = jax.vmap(match_legal_action_mask)(env)
            logits, v = state.apply_fn(state.params, obs, critic)
            logits = mask_logits(logits, legal)
            move = jax.random.categorical(act_key, logits).astype(jnp.int32)
            if opponent is None:
                rival_obs = jax.vmap(match_observation)(env, 1 - seats)
                rival_logits = policy_logits(net, rival_obs, legal)
                rival = jax.random.categorical(rival_key, rival_logits).astype(jnp.int32)
            else:
                rival = jax.vmap(opponent)(env.round)
            own = env.round.to_move == seats
            action = jnp.where(own, move, rival)
            after, _, done = jax.vmap(match_step)(env, action)
            before = jax.vmap(match_lead)(env)
            lead = jax.vmap(match_lead)(after)
            reward = (lead - before) * (1 - 2 * seats) / cfg.reward.terminal_scale
            # Retain the opponent's turns for the critic and GAE, never for policy gradients.
            tr = MatchTransition(
                obs,
                critic,
                legal,
                action,
                action_log_prob(logits, action),
                v,
                reward,
                done,
                ~env.done,
                own,
                categorical_entropy(logits),
                own & (action // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY),
            )
            return (reset_done_matches(after, reset_key, batch), key), (
                tr,
                jnp.where(done, lead * (1 - 2 * seats), 0),
            )

        (env, rng), (tr, leads) = jax.lax.scan(step, (env, rng), None, length=cfg.ppo.rollout_steps)
        _, last = state.apply_fn(state.params, *views(env))
        return env, rng, tr, last, leads

    return run


def make_update(cfg, *, opponent=None):
    rollout = make_rollout(cfg, opponent=opponent)

    @jax.jit
    def update(state, net, env, rng):
        env, rng, tr, last, leads = rollout(state, net, env, rng)
        rng, key = jax.random.split(rng)
        adv, ret = compute_gae(
            tr.reward, tr.value, tr.done, cfg.ppo.gamma, cfg.ppo.gae_lambda, last
        )
        state, metrics = match_ppo_update(state, tr, adv, ret, key, cfg)
        metrics.update(
            turns=tr.actor_mask.sum(),
            matches=tr.done.sum(),
            lead=leads.sum() / jnp.maximum(1, tr.done.sum()),
            entropy=masked_mean(tr.entropy, tr.actor_mask.astype(jnp.float32)),
        )
        return state, env, rng, metrics

    return update


@jax.jit
def challenge(attacker, target, env, seats, key):
    from lost_cities_jax.match_eval import MATCH_SCAN_STEPS

    def step(pair):
        t, s = pair
        who = s.round.to_move.astype(jnp.int32)
        obs = jax.vmap(match_observation)(s, who)
        legal = jax.vmap(match_legal_action_mask)(s)
        logits = jnp.where(
            (who == seats)[:, None],
            policy_logits(attacker, obs, legal),
            policy_logits(target, obs, legal),
        )
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        return t + 1, jax.vmap(match_step)(s, move)[0]

    _, s = jax.lax.while_loop(
        lambda x: (x[0] < MATCH_SCAN_STEPS) & ~x[1].done.all(), step, (0, env)
    )
    pts = jax.vmap(match_score)(s)
    return (pts[:, 0] - pts[:, 1]) * (1 - 2 * seats), s.done.all()
