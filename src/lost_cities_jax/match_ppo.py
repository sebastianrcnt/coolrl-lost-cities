"""PPO over three-round matches.

Three things differ from the single-round trainer beyond the env swap:

**Asymmetric actor-critic.** The critic never plays, so it is fed the hidden
state (opponent's hand, deck in order) while the actor keeps the masked view. A
state-value baseline may condition on anything action-independent without biasing
the policy gradient, and deal luck is exactly what makes a match-terminal reward
hard to learn from. The trunks are separate so the privileged features cannot
reach the logits.

**Both seats train.** In self-play one network picks both players' moves, but the
single-round trainer stop_gradients the opponent seat and throws those plies away
-- half of every game. Here every ply emits a transition for both seats, each
with its own seat-relative view, value and reward; the actor mask keeps the
policy loss on the seat that actually moved, while the critic learns from both.
Folding the seat axis into the batch keeps each seat's GAE chain independent.

**Reward.** Dense margin sums to the scaled final lead at gamma=1.
Terminal margin pays that lead once. Terminal win pays only its sign.

"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from lost_cities_jax.behavior import behavior_metrics, sample_round
from lost_cities_jax.card_head import CardHead
from lost_cities_jax.match import (
    MatchState,
    match_legal_action_mask,
    match_reset,
    match_score,
    match_step_with_round,
)
from lost_cities_jax.match_obs import (
    MATCH_CRITIC_OBS_DIM,
    MATCH_OBS_DIM,
    match_critic_observation,
    match_observation,
)
from lost_cities_jax.ppo import (
    EpisodeEnd,
    JaxPPOConfig,
    TrainState,
    _append_jsonl,
    _broadcast_done,
    _create_run_dir,
    _write_json,
    action_log_prob,
    categorical_entropy,
    compute_gae,
    mask_logits,
    masked_mean,
    restore_checkpoint,
    save_checkpoint,
)
from lost_cities_jax.types import MAX_STEPS, N_ACTIONS, PLAY

N_SEATS = 2


class MatchTransition(NamedTuple):
    obs: jax.Array
    critic_obs: jax.Array
    legal_mask: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    active: jax.Array
    actor_mask: jax.Array
    entropy: jax.Array
    play_action: jax.Array


class MatchActorCritic(nn.Module):
    """Separate trunks, so the critic's privileged input cannot reach the logits."""

    hidden_size: int = 512
    num_layers: int = 3
    card_head: str = "none"
    bf16: bool = False

    @nn.compact
    def __call__(self, obs: jax.Array, critic_obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Dense keeps FP32 master parameters. Return to FP32 before masking,
        # probability calculations, value targets and PPO losses.
        dtype = jnp.bfloat16 if self.bf16 else None
        x = obs
        for _ in range(self.num_layers):
            x = nn.relu(nn.Dense(self.hidden_size, dtype=dtype)(x))
        logits = nn.Dense(N_ACTIONS, dtype=dtype)(x).astype(jnp.float32)

        v = critic_obs
        for _ in range(self.num_layers):
            v = nn.relu(nn.Dense(self.hidden_size, dtype=dtype)(v))
        value = nn.Dense(1, dtype=dtype)(v).astype(jnp.float32)
        if self.card_head != "none":
            if self.card_head not in ("opened", "context"):
                raise ValueError("Unknown card head")
            logits = logits + CardHead(self.card_head == "opened", name="card_head")(obs)
        return logits, jnp.squeeze(value, axis=-1)


def create_match_train_state(cfg: JaxPPOConfig, rng: jax.Array) -> TrainState:
    model = MatchActorCritic(
        cfg.network.hidden_size, cfg.network.num_layers, cfg.network.card_head, cfg.network.bf16
    )
    params = model.init(
        rng,
        jnp.zeros((1, MATCH_OBS_DIM), dtype=jnp.float32),
        jnp.zeros((1, MATCH_CRITIC_OBS_DIM), dtype=jnp.float32),
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.ppo.max_grad_norm),
        optax.adam(cfg.ppo.learning_rate),
    )
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def match_reward(before, after, active, terminal, cfg):
    """Seat zero reward, with terminal set only at the end of the third round."""
    if cfg.mode == "dense_margin":
        return jnp.where(active, (after - before) / cfg.terminal_scale, 0.0)
    if cfg.mode == "terminal_margin":
        return jnp.where(terminal, after / cfg.terminal_scale, 0.0)
    if cfg.mode == "terminal_win":
        return jnp.where(terminal, jnp.sign(after), 0.0)
    raise ValueError(f"Unknown reward mode: {cfg.mode}")


def match_lead(env: MatchState) -> jax.Array:
    """Running match total from seat 0's side, in raw points."""
    totals = match_score(env)
    return (totals[0] - totals[1]).astype(jnp.float32)


def reset_done_matches(env: MatchState, rng: jax.Array, batch: int) -> MatchState:
    fresh = jax.vmap(match_reset)(jax.random.split(rng, batch))
    return jax.tree_util.tree_map(
        lambda old, new: jnp.where(_broadcast_done(env.done, old), new, old), env, fresh
    )


def _seat_views(env: MatchState, seats: jax.Array):
    obs = jax.vmap(lambda s: jax.vmap(match_observation, in_axes=(0, None))(env, s))(seats)
    critic = jax.vmap(lambda s: jax.vmap(match_critic_observation, in_axes=(0, None))(env, s))(
        seats
    )
    return obs, critic


def _episode_end(env: MatchState, terminal: jax.Array, episode_return: jax.Array) -> EpisodeEnd:
    lead = jax.vmap(match_lead)(env)
    opened = jnp.sum(env.round.col_len[:, 0, :] > 0, axis=-1)
    return EpisodeEnd(
        done=terminal,
        episode_return=episode_return,
        length=env.round.step_count,
        opened_colors=opened,
        positive_expeditions=lead.astype(jnp.int32),  # final match lead, in points
        hit_max_steps=env.round.step_count >= MAX_STEPS,
    )


def match_episode_metrics(transitions: MatchTransition, episodes: EpisodeEnd) -> dict:
    done = episodes.done.astype(jnp.float32)
    completed = jnp.sum(done)
    denom = jnp.maximum(completed, 1.0)
    actor_count = jnp.sum(transitions.actor_mask)
    lead = episodes.positive_expeditions.astype(jnp.float32)
    return {
        "return_mean": jnp.sum(episodes.episode_return * done) / denom,
        "match_lead_mean": jnp.sum(lead * done) / denom,
        "match_win_rate": jnp.sum((lead > 0).astype(jnp.float32) * done) / denom,
        "final_round_length_mean": jnp.sum(episodes.length.astype(jnp.float32) * done) / denom,
        "max_steps_rate": jnp.sum(episodes.hit_max_steps.astype(jnp.float32) * done) / denom,
        "play_action_rate": jnp.sum(transitions.play_action) / jnp.maximum(actor_count, 1),
        "entropy_mean": masked_mean(
            transitions.entropy, transitions.actor_mask.astype(jnp.float32)
        ),
        "learner_actions": actor_count,
        "matches_completed": completed,
    }


def make_match_rollout_fn(cfg: JaxPPOConfig):
    batch = cfg.ppo.batch_games
    limit = cfg.ppo.opening_limit
    if limit is not None and limit not in (3, 4):
        raise ValueError("Training caps must be 3 or 4")
    seats = jnp.arange(N_SEATS, dtype=jnp.int32)

    @jax.jit
    def rollout_fn(state: TrainState, env: MatchState, rng: jax.Array):
        def body(carry, _):
            env, episode_return, key = carry
            key, act_key, reset_key = jax.random.split(key, 3)

            obs, critic_obs = _seat_views(env, seats)
            legal = jax.vmap(match_legal_action_mask)(env)
            if limit is not None:
                from lost_cities_jax.opponents import restrict_openings

                legal = jax.vmap(restrict_openings, (0, 0, None))(env.round, legal, limit)
            legal_both = jnp.broadcast_to(legal, (N_SEATS, batch, N_ACTIONS))

            to_move = env.round.to_move.astype(jnp.int32)
            actor_obs = obs[to_move, jnp.arange(batch)]
            logits, value = state.apply_fn(state.params, actor_obs, critic_obs)
            masked = mask_logits(logits, legal)
            # Keep the original per-seat random draws for seeded rollouts.
            sampled = jax.random.categorical(
                act_key, masked, axis=-1, shape=(N_SEATS, batch)
            ).astype(jnp.int32)
            active = ~env.done
            actor_mask = (seats[:, None] == to_move[None, :]) & active[None, :]
            actions = jnp.take_along_axis(sampled, to_move[None, :], axis=0)[0]
            log_prob = jnp.where(actor_mask, action_log_prob(masked, actions), 0)
            entropy = jnp.where(actor_mask, categorical_entropy(masked), 0)

            before = jax.vmap(match_lead)(env)
            next_env, _, _, board = jax.vmap(match_step_with_round)(env, actions)
            sample = jax.vmap(sample_round)(board, active)
            after = jax.vmap(match_lead)(next_env)

            done = next_env.done
            terminal = active & done
            reward0 = match_reward(before, after, active, terminal, cfg.reward)
            # Zero-sum: seat 1 sees exactly the negation.
            reward = jnp.stack([reward0, -reward0], axis=0)

            played = ((actions % 12) // 6 == PLAY)[None, :] & actor_mask
            transition = MatchTransition(
                obs=obs,
                critic_obs=critic_obs,
                legal_mask=legal_both,
                action=jnp.broadcast_to(actions, (N_SEATS, batch)),
                log_prob=log_prob,
                value=value,
                reward=reward,
                done=jnp.broadcast_to(done, (N_SEATS, batch)),
                active=jnp.broadcast_to(active, (N_SEATS, batch)),
                actor_mask=actor_mask,
                entropy=entropy,
                play_action=played,
            )

            episode_return = episode_return + reward0
            episode = _episode_end(next_env, terminal, episode_return)
            next_env = reset_done_matches(next_env, reset_key, batch)
            episode_return = jnp.where(done, 0.0, episode_return)
            return (next_env, episode_return, key), (transition, episode, sample)

        init_return = jnp.zeros((batch,), dtype=jnp.float32)
        (next_env, _, rng), (transitions, episodes, samples) = jax.lax.scan(
            body, (env, init_return, rng), xs=None, length=cfg.ppo.rollout_steps
        )

        # Fold the seat axis into the batch: each column is then an independent
        # episode chain, which is exactly what GAE wants.
        transitions = jax.tree_util.tree_map(
            lambda x: x.reshape((x.shape[0], N_SEATS * batch, *x.shape[3:])), transitions
        )
        final_obs, final_critic = _seat_views(next_env, seats)
        _, last_value = state.apply_fn(state.params, final_obs, final_critic)
        last_value = last_value.reshape((N_SEATS * batch,))

        metrics = match_episode_metrics(transitions, episodes)
        metrics.update(behavior_metrics(samples, transitions.action, transitions.actor_mask))
        return next_env, transitions, last_value, metrics

    return rollout_fn


def match_ppo_update(
    state: TrainState,
    transitions: MatchTransition,
    advantages: jax.Array,
    returns: jax.Array,
    rng: jax.Array,
    cfg: JaxPPOConfig,
    *,
    paired_seats: bool = False,
) -> tuple[TrainState, dict[str, jax.Array]]:
    batch_size = int(transitions.reward.size)
    # Self-play has one policy sample and two value targets per turn.
    # Single-seat attacker runs and uneven splits keep the row-wise path.
    games = transitions.reward.shape[1] // N_SEATS
    paired = paired_seats and batch_size % (N_SEATS * cfg.ppo.minibatches) == 0
    samples = batch_size // N_SEATS if paired else batch_size
    minibatch_size = samples // cfg.ppo.minibatches
    flat = jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[2:])), transitions)
    flat_advantages = advantages.reshape((batch_size,))
    flat_returns = returns.reshape((batch_size,))

    actor_mask = flat.actor_mask.astype(jnp.float32)
    adv_mean = masked_mean(flat_advantages, actor_mask)
    adv_std = jnp.sqrt(masked_mean((flat_advantages - adv_mean) ** 2, actor_mask) + 1.0e-8)
    flat_advantages = (flat_advantages - adv_mean) / adv_std

    def loss_fn(params, mb, mb_adv, critic_idx):
        logits, value = state.apply_fn(params, mb.obs, flat.critic_obs[critic_idx])
        mb_returns = flat_returns[critic_idx]
        masked_logits = mask_logits(logits, mb.legal_mask)
        log_prob = action_log_prob(masked_logits, mb.action)
        entropy = categorical_entropy(masked_logits)
        ratio = jnp.exp(log_prob - mb.log_prob)
        actor_weight = mb.actor_mask.astype(jnp.float32)
        active_weight = flat.active[critic_idx].astype(jnp.float32)
        unclipped = ratio * mb_adv
        clipped = jnp.clip(ratio, 1.0 - cfg.ppo.clip_epsilon, 1.0 + cfg.ppo.clip_epsilon) * mb_adv
        actor_loss = -masked_mean(jnp.minimum(unclipped, clipped), actor_weight)
        value_loss = masked_mean((mb_returns - value) ** 2, active_weight)
        entropy_loss = masked_mean(entropy, actor_weight)
        loss = actor_loss + cfg.ppo.value_coef * value_loss - cfg.ppo.entropy_coef * entropy_loss
        return loss, {
            "loss": loss,
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "entropy_loss": entropy_loss,
            "approx_kl": masked_mean(mb.log_prob - log_prob, actor_weight),
        }

    def epoch_update(carry, key):
        train_state = carry
        permutation = jax.random.permutation(key, samples)

        def minibatch_update(carry, idx):
            train_state, accum = carry
            mb_idx = jax.lax.dynamic_slice(permutation, (idx * minibatch_size,), (minibatch_size,))
            if paired:
                # Rollout columns are [all seat 0 games, all seat 1 games].
                first = mb_idx + (mb_idx // games) * games
                second = first + games
                critic_idx = jnp.concatenate((first, second))
                mb_idx = jnp.where(flat.actor_mask[first], first, second)
            else:
                critic_idx = mb_idx
            mb = jax.tree_util.tree_map(lambda x: x[mb_idx], flat)
            (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                train_state.params, mb, flat_advantages[mb_idx], critic_idx
            )
            train_state = train_state.apply_gradients(grads=grads)
            accum = jax.tree_util.tree_map(lambda a, b: a + b, accum, metrics)
            return (train_state, accum), None

        zeros = {
            key: jnp.array(0.0)
            for key in ("loss", "actor_loss", "value_loss", "entropy_loss", "approx_kl")
        }
        (train_state, metrics), _ = jax.lax.scan(
            minibatch_update, (train_state, zeros), jnp.arange(cfg.ppo.minibatches)
        )
        metrics = jax.tree_util.tree_map(lambda x: x / cfg.ppo.minibatches, metrics)
        return train_state, metrics

    keys = jax.random.split(rng, cfg.ppo.epochs)
    state, metrics = jax.lax.scan(epoch_update, state, keys)
    return state, jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), metrics)


def make_match_train_iteration(cfg: JaxPPOConfig):
    rollout_fn = make_match_rollout_fn(cfg)

    @jax.jit
    def train_iteration(state: TrainState, env: MatchState, rng: jax.Array):
        rng, rollout_key, update_key = jax.random.split(rng, 3)
        env, transitions, last_value, stats = rollout_fn(state, env, rollout_key)
        advantages, returns = compute_gae(
            transitions.reward,
            transitions.value,
            transitions.done,
            cfg.ppo.gamma,
            cfg.ppo.gae_lambda,
            last_value,
        )
        state, update_metrics = match_ppo_update(
            state, transitions, advantages, returns, update_key, cfg, paired_seats=True
        )
        return state, env, rng, {**stats, **update_metrics}

    return train_iteration


def match_train(
    cfg: JaxPPOConfig, *, resume: Path | None = None, snapshots: tuple[int, ...] = ()
) -> Path:
    run_dir = _create_run_dir(cfg)
    _write_json(run_dir / "config.json", asdict(cfg))
    metrics_path = run_dir / "metrics.jsonl"

    rng = jax.random.PRNGKey(cfg.run.seed)
    rng, init_key, reset_key = jax.random.split(rng, 3)
    state = create_match_train_state(cfg, init_key)
    if resume:
        state = restore_checkpoint(resume, state)
    if 0 in snapshots:
        save_checkpoint(run_dir / "update0000", state, cfg)

    env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset_key, cfg.ppo.batch_games))
    train_iteration = make_match_train_iteration(cfg)

    start = time.perf_counter()
    learner_actions_seen = 0
    for update in range(cfg.run.total_updates):
        iter_start = time.perf_counter()
        state, env, rng, metrics = train_iteration(state, env, rng)
        jax.tree_util.tree_leaves(metrics)[0].block_until_ready()

        row = {
            key: float(value) if getattr(value, "shape", ()) == () else value.tolist()
            for key, value in metrics.items()
        }
        learner_actions_seen += int(row["learner_actions"])
        row.update(
            update=update,
            learner_actions_total=learner_actions_seen,
            iteration_seconds=time.perf_counter() - iter_start,
            elapsed_seconds=time.perf_counter() - start,
        )
        _append_jsonl(metrics_path, row)
        if update % cfg.run.log_every == 0:
            print(
                json.dumps(
                    {
                        "update": update,
                        "match_win_rate": row["match_win_rate"],
                        "match_lead_mean": row["match_lead_mean"],
                        "matches_completed": row["matches_completed"],
                        "entropy_mean": row["entropy_mean"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if update + 1 in snapshots:
            save_checkpoint(run_dir / f"update{update + 1:04d}", state, cfg)
        if cfg.run.checkpoint_every and (update + 1) % cfg.run.checkpoint_every == 0:
            save_checkpoint(run_dir / "latest", state, cfg)

    save_checkpoint(run_dir / "latest", state, cfg)
    return run_dir
