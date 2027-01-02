"""PPO over three-round matches.

Three things differ from the single-round trainer beyond the env swap:

**Asymmetric actor-critic.** The critic never plays, so it is fed the hidden
state (opponent's hand, deck in order) while the actor keeps the masked view. A
state-value baseline may condition on anything action-independent without biasing
the policy gradient, and deal luck is exactly what makes a match-terminal reward
hard to learn from. The trunks are separate so the privileged features cannot
reach the logits. Pure MLP instead gives both trunks the same minimal seat view.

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
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from lost_cities_jax import bidi, colors
from lost_cities_jax.behavior import behavior_metrics, sample_round
from lost_cities_jax.card_head import CardHead
from lost_cities_jax.match import (
    N_ROUNDS,
    MatchState,
    match_legal_action_mask,
    match_reset,
    match_reset_from,
    match_score,
    match_step_with_round,
)
from lost_cities_jax.match_obs import (
    MATCH_CRITIC_OBS_DIM,
    MATCH_OBS_DIM,
    PURE_DIM,
    match_critic_observation,
    match_observation,
    pure_observation,
    with_pile_order,
    with_thermometers,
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
from lost_cities_jax.types import DECK_DRAWS, MAX_STEPS, N_ACTIONS, PLAY

N_SEATS = 2
LOSS_METRICS = ("loss", "actor_loss", "value_loss", "entropy_loss", "approx_kl")
MIN_MATCH_PLIES = N_ROUNDS * DECK_DRAWS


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
    search_target: jax.Array | None = None
    logits: jax.Array | None = None  # kept only for kl_coef


def color_shape(net) -> colors.Shape:
    return colors.Shape(
        net.color_width, net.color_depth, uniform=net.color_uniform, ffn=net.color_ffn
    )


class MatchActorCritic(nn.Module):
    """Separate trunks, so the critic's privileged input cannot reach the logits."""

    hidden_size: int = 512
    num_layers: int = 3
    card_head: str = "none"
    bf16: bool = False
    actor: str = "mlp"
    bidi_depth: int = 1
    bidi_norm: int = 1
    color_width: int = 128
    color_depth: int = 2
    color_uniform: bool = False
    color_ffn: int = 2
    critic: str = "mlp"
    critic_readout: str = "mean"  # color critic: "mean" or "pool"
    pile_order: bool = False  # changes the inputs, not the network
    thermometers: bool = False  # MLP actor: append "at least k" columns
    critic_thermometers: bool = False  # the same columns for the critic
    pure_mlp: bool = False

    @nn.compact
    def __call__(self, obs: jax.Array, critic_obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Dense keeps FP32 master parameters. Return to FP32 before masking,
        # probability calculations, value targets and PPO losses.
        dtype = jnp.bfloat16 if self.bf16 else None
        if self.actor == "bidi":
            # obs holds bidi.inputs rows here, not the full observation.
            shape = bidi.Shape(depth=self.bidi_depth, norm=self.bidi_norm)
            weights = self.param("bidi", bidi.init_weights, shape)
            logits = bidi.train_logits(weights, obs, shape, dtype or jnp.float32)
        elif self.actor == "color":
            shape = color_shape(self)
            weights = self.param("colors", colors.init_weights, shape)
            logits = colors.logits(weights, obs, shape, dtype or jnp.float32)
        else:
            x = with_thermometers(obs) if self.thermometers else obs
            for _ in range(self.num_layers):
                x = nn.relu(nn.Dense(self.hidden_size, dtype=dtype)(x))
            logits = nn.Dense(N_ACTIONS, dtype=dtype)(x).astype(jnp.float32)

        if self.critic == "color":
            readout = self.critic_readout
            weights = self.param("critic_colors", colors.init_critic, colors.Shape(), readout)
            value = colors.critic_value(
                weights, critic_obs, dtype=dtype or jnp.float32, readout=readout
            )
            return logits, value
        v = with_thermometers(critic_obs) if self.critic_thermometers else critic_obs
        for _ in range(self.num_layers):
            v = nn.relu(nn.Dense(self.hidden_size, dtype=dtype)(v))
        value = nn.Dense(1, dtype=dtype)(v).astype(jnp.float32)
        if self.card_head != "none":
            if self.card_head not in ("opened", "context"):
                raise ValueError("Unknown card head")
            logits = logits + CardHead(self.card_head == "opened", name="card_head")(obs)
        return logits, jnp.squeeze(value, axis=-1)


def critic_dim(cfg: JaxPPOConfig) -> int:
    return PURE_DIM if cfg.network.pure_mlp else MATCH_CRITIC_OBS_DIM


def actor_dim(cfg: JaxPPOConfig) -> int:
    if cfg.network.pure_mlp:
        return PURE_DIM
    return bidi.INPUT_DIM if cfg.network.actor == "bidi" else MATCH_OBS_DIM


def create_match_train_state(cfg: JaxPPOConfig, rng: jax.Array) -> TrainState:
    net = cfg.network
    if net.pure_mlp and (
        net.actor != "mlp"
        or net.critic != "mlp"
        or net.card_head != "none"
        or net.pile_order
        or net.thermometers
        or net.critic_thermometers
    ):
        raise ValueError("Pure PPO requires plain MLPs without extra features")
    if net.actor not in ("mlp", "bidi", "color"):
        raise ValueError(f"Unknown actor: {net.actor}")
    if net.actor == "bidi" and (
        net.card_head != "none" or not 1 <= net.bidi_depth <= 8 or net.bidi_norm not in (0, 1, 2)
    ):
        raise ValueError("Transformer actors need 1-8 blocks, norm 0-2 and no card head")
    if net.actor == "color" and (
        net.card_head != "none" or net.color_width % 32 or not 1 <= net.color_depth <= 8
    ):
        raise ValueError("Color transformers need width 32n, 1-8 blocks and no card head")
    if net.critic not in ("mlp", "color") or net.critic_readout not in ("mean", "pool"):
        raise ValueError(f"Unknown critic: {net.critic}, {net.critic_readout}")
    if net.critic == "color" and (net.card_head != "none" or net.critic_thermometers):
        raise ValueError("The color critic supports neither a card head nor thermometers")
    if net.thermometers and (net.actor != "mlp" or net.card_head != "none"):
        raise ValueError("Thermometer inputs need the plain MLP actor")
    if net.actor == "bidi" and net.pile_order:
        raise ValueError("The card transformer does not support pile order")
    model = MatchActorCritic(**asdict(net))
    params = model.init(
        rng,
        jnp.zeros((1, actor_dim(cfg)), dtype=jnp.float32),
        jnp.zeros((1, critic_dim(cfg)), dtype=jnp.float32),
    )
    tx = optax.chain(
        optax.clip_by_global_norm(cfg.ppo.max_grad_norm),
        optax.adam(cfg.ppo.learning_rate),
    )
    return TrainState.create(apply_fn=model.apply, params=params, tx=tx)


def learning_rate_scale(cfg: JaxPPOConfig, step: jax.Array) -> jax.Array:
    """Factor for Adam's update, kept out of the optimizer so checkpoints stay compatible."""
    done = step / (cfg.run.total_updates * cfg.ppo.epochs * cfg.ppo.minibatches)
    return 1 + (cfg.ppo.learning_rate_end / cfg.ppo.learning_rate - 1) * jnp.minimum(done, 1.0)


def gae_lambda(cfg: JaxPPOConfig, step: jax.Array) -> float | jax.Array:
    ppo = cfg.ppo
    if ppo.gae_lambda_end is None:
        return ppo.gae_lambda
    update = step // (ppo.epochs * ppo.minibatches)
    done = (update - ppo.gae_lambda_from) / max(1, ppo.gae_lambda_to - ppo.gae_lambda_from)
    return ppo.gae_lambda + (ppo.gae_lambda_end - ppo.gae_lambda) * jnp.clip(done, 0.0, 1.0)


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


def _match_pool(rng: jax.Array, steps: int, batch: int, cut: int | None = None) -> MatchState:
    """Fresh matches for one rollout, indexed (match, game).

    A match lasts at least three rounds of 44 deck draws, which bounds how many
    can end in one rollout. Shuffling them up front replaces a shuffle per ply.
    """
    count = 1 + (steps - 1) // min(MIN_MATCH_PLIES, cut or MIN_MATCH_PLIES)
    keys = jax.random.split(rng, count * batch)
    pool = jax.vmap(match_reset)(keys)
    return jax.tree_util.tree_map(lambda x: x.reshape((count, batch, *x.shape[1:])), pool)


def _pack(tree) -> jax.Array:
    """Per-game fields as one word array, so a ply costs one write instead of one per field."""
    words = [
        (jax.lax.bitcast_convert_type(x, jnp.int32) if x.dtype == jnp.float32 else x)
        .astype(jnp.int32)
        .reshape((x.shape[0], -1))
        for x in jax.tree_util.tree_leaves(tree)
    ]
    return jnp.concatenate(words, axis=1)


def _unpack(words: jax.Array, like):
    """Invert ``_pack`` after a scan stacked the words over time."""
    leaves, treedef = jax.tree_util.tree_flatten(like)
    out, start = [], 0
    for x in leaves:
        width = math.prod(x.shape[1:])
        part = words[..., start : start + width].reshape((words.shape[0], *x.shape))
        start += width
        if x.dtype == jnp.float32:
            part = jax.lax.bitcast_convert_type(part, jnp.float32)
        out.append(part.astype(x.dtype))
    return jax.tree_util.tree_unflatten(treedef, out)


@jax.jit
def replay_last_round(orders: jax.Array, moves: jax.Array) -> tuple[MatchState, jax.Array]:
    """Third rounds after ``moves`` on decks ``orders``, following two rounds of discards."""

    def run(deck, actions):
        first = jnp.arange(orders.shape[1], dtype=deck.dtype)
        env = match_reset_from(jnp.stack([first, first, deck]), jnp.zeros(3))

        def apply(env, action):
            legal = match_legal_action_mask(env)[action]
            return match_step_with_round(env, action)[0], legal

        discards = jnp.full(2 * MIN_MATCH_PLIES // 3, 6, actions.dtype)
        env, legal = jax.lax.scan(apply, env, jnp.concatenate([discards, actions]))
        return env, legal.all()

    return jax.vmap(run)(orders, moves)


def load_starts(path: str | Path) -> MatchState:
    with np.load(path) as data:
        orders, moves = data["orders"], data["moves"].astype(np.int32)
    parts = [
        replay_last_round(orders[i : i + 4096], moves[i : i + 4096])
        for i in range(0, len(orders), 4096)
    ]
    if not all(bool(legal.all()) for _, legal in parts):
        raise ValueError(f"Illegal moves in {path}")
    return jax.tree_util.tree_map(lambda *x: jnp.concatenate(x), *(env for env, _ in parts))


def make_match_rollout_fn(cfg: JaxPPOConfig):
    search_cfg = cfg.ismcts
    if search_cfg.simulations:
        if not cfg.network.pure_mlp or cfg.reward.mode != "dense_margin" or cfg.ppo.gamma != 1:
            raise ValueError("ISMCTS needs Pure MLP, dense_margin and gamma=1")
        if cfg.ppo.opening_limit is not None or cfg.ppo.round_cut is not None:
            raise ValueError("ISMCTS requires uncapped matches")
        if search_cfg.simulations < 1 or search_cfg.max_depth < 1 or search_cfg.c_puct <= 0:
            raise ValueError("Invalid ISMCTS search budget or exploration constant")
    batch = cfg.ppo.batch_games
    steps = cfg.ppo.rollout_steps
    limit = cfg.ppo.opening_limit
    if limit is not None and limit not in (3, 4):
        raise ValueError("Training caps must be 3 or 4")
    round_cut = cfg.ppo.round_cut
    if round_cut is not None and round_cut < 1:
        raise ValueError("round_cut must be positive")
    starts, start_games = None, cfg.ppo.start_games
    if bool(cfg.ppo.starts) != bool(start_games) or not 0 <= start_games <= batch:
        raise ValueError("starts needs start_games between 1 and batch_games")
    if start_games:
        starts = load_starts(cfg.ppo.starts)
    seats = jnp.arange(N_SEATS, dtype=jnp.int32)
    games = jnp.arange(batch)
    # Dense layers cast to BF16 anyway, so storing the views that way changes no
    # result. The card head reads its features in FP32.
    bf16 = cfg.network.bf16 and cfg.network.card_head == "none"
    view_dtype = jnp.bfloat16 if bf16 else jnp.float32
    no_obs = jnp.zeros((1, actor_dim(cfg)), view_dtype)
    transformer = cfg.network.actor == "bidi"
    width = critic_dim(cfg)
    public_width = PURE_DIM if cfg.network.pure_mlp else MATCH_OBS_DIM
    no_critic_obs = jnp.zeros((1, width), view_dtype)

    def critic_views(env):
        observe = pure_observation if cfg.network.pure_mlp else match_critic_observation
        view = jax.vmap(observe, in_axes=(None, 0))
        views = jax.vmap(view, in_axes=(0, None), out_axes=1)(env, seats)
        if cfg.network.pile_order:
            order = jax.vmap(with_pile_order, in_axes=(0, None))
            views = jax.vmap(order, in_axes=(1, 0), out_axes=1)(views, env.round)
        return views.astype(view_dtype)

    @jax.jit
    def rollout_fn(state: TrainState, env: MatchState, rng: jax.Array):
        rng, pool_key = jax.random.split(rng)
        pool = _match_pool(pool_key, steps, batch, round_cut)
        if starts is not None:
            picks = jax.random.randint(
                jax.random.fold_in(pool_key, 1), (steps, start_games), 0, len(starts.done)
            )
        params = state.params
        if bf16:
            # Dense repeats this cast on every call; the weights are fixed here.
            params = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), params)
        if transformer:
            shape = bidi.Shape(depth=cfg.network.bidi_depth, norm=cfg.network.bidi_norm)
            policy = bidi.make_policy(params["params"]["bidi"], shape, view_dtype)
        elif cfg.network.actor == "color":
            shape = color_shape(cfg.network)
            policy = colors.make_policy(params["params"]["colors"], shape, view_dtype)
        else:

            def policy(obs):
                return state.apply_fn(params, obs, no_critic_obs)[0]

        layout = None

        # The loop only plays. Everything the moves do not depend on (values, log
        # probabilities, rewards, metrics) is computed in one batch afterwards.
        def body(carry, _):
            nonlocal layout
            env, episode_return, used, key = carry
            key, act_key = jax.random.split(key)

            critic_obs = critic_views(env)
            legal = jax.vmap(match_legal_action_mask)(env)
            if limit is not None:
                from lost_cities_jax.opponents import restrict_openings

                legal = jax.vmap(restrict_openings, (0, 0, None))(env.round, legal, limit)

            to_move = env.round.to_move.astype(jnp.int32)
            # The critic view starts with the same seat's actor view.
            actor_obs = jnp.where(
                to_move[:, None] == 0,
                critic_obs[0, :, :public_width],
                critic_obs[1, :, :public_width],
            )
            if transformer:
                actor_obs = bidi.inputs(actor_obs, env.carry, to_move)
            logits = policy(actor_obs)
            target = None
            sampling_logits = mask_logits(logits, legal)
            if search_cfg.simulations:
                from lost_cities_jax.ismcts import search

                def evaluate(actor, critic):
                    return state.apply_fn(params, actor, critic)

                act_key, search_key = jax.random.split(act_key)
                visits = jax.vmap(
                    lambda e, k, prior: search(
                        e, k, evaluate, search_cfg, cfg.reward.terminal_scale, prior
                    )
                )(env, jax.random.split(search_key, batch), logits)
                target = visits / search_cfg.simulations
                sampling_logits = jnp.log(target)
            actions = jax.random.categorical(act_key, sampling_logits).astype(jnp.int32)
            active = ~env.done

            before = jax.vmap(match_lead)(env)
            next_env, _, _, board = jax.vmap(match_step_with_round)(env, actions)
            sample = jax.vmap(sample_round)(board, active)
            after = jax.vmap(match_lead)(next_env)

            done = next_env.done
            terminal = active & done
            reward0 = match_reward(before, after, active, terminal, cfg.reward)
            episode_return = episode_return + reward0
            episode = _episode_end(next_env, terminal, episode_return)

            cut = jnp.zeros_like(done)
            if round_cut is not None:
                cut = active & ~done & (next_env.round.step_count >= round_cut)
            ended = done | cut
            if starts is None:
                fresh = jax.tree_util.tree_map(lambda x: x[used, games], pool)
            else:
                # These games can end every ply, more often than the pool allows for.
                new, old = jnp.arange(start_games), batch - start_games
                pick = picks[used[old:], new]
                fresh = jax.tree_util.tree_map(
                    lambda x, s: jnp.concatenate([x[used[:old], games[:old]], s[pick]]),
                    pool,
                    starts,
                )
            next_env = jax.tree_util.tree_map(
                lambda old, new: jnp.where(_broadcast_done(ended, old), new, old), next_env, fresh
            )
            used = used + ended
            episode_return = jnp.where(ended, 0.0, episode_return)
            step = (actions, to_move, active & ~cut, ended, cut, reward0, episode, sample)
            layout = jax.eval_shape(lambda: step)
            # The MLP view is a slice of the critic view, so only the transformer stores its own.
            views = (critic_obs, actor_obs if transformer else None)
            return (next_env, episode_return, used, key), (
                views,
                legal,
                logits,
                _pack(step),
                target,
            )

        zeros = jnp.zeros((batch,), dtype=jnp.float32)
        used = jnp.zeros((batch,), dtype=jnp.int32)
        init = (env, zeros, used, rng)
        (next_env, _, _, _), ((critic_obs, actor_obs), legal, logits, step, target) = jax.lax.scan(
            body, init, xs=None, length=steps
        )
        actions, to_move, active, done, cut, reward0, episodes, samples = _unpack(step, layout)

        # Fold the seat axis into the batch: each column is then an independent
        # episode chain, which is exactly what GAE wants.
        def both(x):
            return jnp.concatenate((x, x), axis=1)

        critic_obs = critic_obs.reshape((steps, N_SEATS * batch, width))
        final_critic = critic_views(next_env).reshape((1, N_SEATS * batch, width))
        _, value = state.apply_fn(
            params,
            no_obs,
            jnp.concatenate((critic_obs, final_critic)).reshape((-1, width)),
        )
        value = value.reshape((steps + 1, N_SEATS * batch))

        masked = mask_logits(logits, legal).reshape((-1, N_ACTIONS))
        log_prob = action_log_prob(masked, actions.reshape((-1,))).reshape(actions.shape)
        entropy = categorical_entropy(masked).reshape(actions.shape)
        actor_mask = jnp.concatenate(((to_move == 0) & active, (to_move == 1) & active), axis=1)
        transitions = MatchTransition(
            obs=both(actor_obs) if transformer else critic_obs[..., :public_width],
            critic_obs=critic_obs,
            legal_mask=both(legal),
            action=both(actions),
            log_prob=jnp.where(actor_mask, both(log_prob), 0),
            value=value[:-1],
            # Zero-sum: seat 1 sees exactly the negation. The ply that cuts a match is not
            # trained on, and ending there with its own value lets earlier plies bootstrap.
            reward=jnp.where(both(cut), value[:-1], jnp.concatenate((reward0, -reward0), axis=1)),
            done=both(done),
            active=both(active),
            actor_mask=actor_mask,
            entropy=jnp.where(actor_mask, both(entropy), 0),
            play_action=both((actions % 12) // 6 == PLAY) & actor_mask,
            search_target=both(target) if target is not None else None,
            logits=both(logits) if cfg.ppo.kl_coef else None,
        )

        metrics = match_episode_metrics(transitions, episodes)
        metrics["cut_matches"] = jnp.sum(cut)
        if starts is not None:
            # Plies right after a restart, and how many of them drew the last stock card.
            first = done[:-1, batch - start_games :]
            metrics["start_visits"] = jnp.sum(first)
            metrics["start_finishes"] = jnp.sum(first & (done & ~cut)[1:, batch - start_games :])
        metrics.update(behavior_metrics(samples, transitions.action, transitions.actor_mask))
        return next_env, transitions, value[-1], metrics

    return rollout_fn


def entropy_reward(transitions: MatchTransition, scale: float) -> jax.Array:
    """Zero-sum bonus: the mover earns its policy's entropy and the other seat pays it."""
    own = scale * transitions.entropy
    return own - jnp.roll(own, own.shape[1] // N_SEATS, axis=1)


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
    entropy_coef = cfg.ppo.entropy_coef
    if cfg.ppo.entropy_coef_end is not None:
        done = state.step / (cfg.run.total_updates * cfg.ppo.epochs * cfg.ppo.minibatches)
        change = cfg.ppo.entropy_coef_end - entropy_coef
        entropy_coef = entropy_coef + change * jnp.minimum(done, 1.0)
    if price := cfg.ppo.entropy_reward + cfg.ppo.entropy_price:
        # Advantages are divided by their deviation, so the same price needs the same division.
        entropy_coef = entropy_coef + price / adv_std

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
        kl = mb.log_prob - log_prob
        if mb.search_target is not None:
            # Search sampled the moves, so fit visit frequencies instead of
            # treating them as on-policy PPO samples.
            log_policy = jax.nn.log_softmax(masked_logits)
            cross_entropy = -(mb.search_target * log_policy).sum(-1)
            actor_loss = masked_mean(cross_entropy, actor_weight)
            kl = cross_entropy + jax.scipy.special.xlogy(mb.search_target, mb.search_target).sum(-1)
        if cfg.ppo.kl_coef:
            new, old = (
                jax.nn.log_softmax(x)
                for x in (masked_logits, mask_logits(mb.logits, mb.legal_mask))
            )
            kl = jnp.where(mb.legal_mask, jnp.exp(new) * (new - old), 0).sum(-1)
            actor_loss = actor_loss + cfg.ppo.kl_coef * masked_mean(kl, actor_weight)
        value_loss = masked_mean((mb_returns - value) ** 2, active_weight)
        entropy_loss = masked_mean(entropy, actor_weight)
        loss = actor_loss + cfg.ppo.value_coef * value_loss - entropy_coef * entropy_loss
        return loss, {
            "loss": loss,
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "entropy_loss": entropy_loss,
            "approx_kl": masked_mean(kl, actor_weight),
        }

    # Clipping and Adam on one vector take two kernels instead of three per weight
    # array. The update is elementwise apart from the global norm.
    treedef = jax.tree_util.tree_structure(state.params)
    _, unravel = ravel_pytree(state.params)

    def is_params(x):
        return jax.tree_util.tree_structure(x) == treedef

    def flatten(tree):
        return jax.tree_util.tree_map(
            lambda x: ravel_pytree(x)[0] if is_params(x) else x, tree, is_leaf=is_params
        )

    template = state.opt_state
    state = state.replace(params=ravel_pytree(state.params)[0], opt_state=flatten(template))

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
            mb = jax.tree_util.tree_map(lambda x: x[mb_idx], flat._replace(obs=None))
            own_obs = not paired or cfg.network.actor == "bidi"
            obs = flat.obs if own_obs else flat.critic_obs[:, : actor_dim(cfg)]
            mb = mb._replace(obs=obs[mb_idx])
            (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                unravel(train_state.params), mb, flat_advantages[mb_idx], critic_idx
            )
            updates, opt_state = train_state.tx.update(
                ravel_pytree(grads)[0], train_state.opt_state, train_state.params
            )
            if cfg.ppo.learning_rate_end is not None:
                updates = updates * learning_rate_scale(cfg, train_state.step)
            train_state = train_state.replace(
                step=train_state.step + 1,
                params=optax.apply_updates(train_state.params, updates),
                opt_state=opt_state,
            )
            accum = accum + jnp.stack([metrics[name] for name in LOSS_METRICS])
            return (train_state, accum), None

        zeros = jnp.zeros(len(LOSS_METRICS))
        (train_state, metrics), _ = jax.lax.scan(
            minibatch_update, (train_state, zeros), jnp.arange(cfg.ppo.minibatches)
        )
        return train_state, metrics / cfg.ppo.minibatches

    keys = jax.random.split(rng, cfg.ppo.epochs)
    state, metrics = jax.lax.scan(epoch_update, state, keys)
    opt_state = jax.tree_util.tree_map(
        lambda like, x: unravel(x) if is_params(like) else x,
        template,
        state.opt_state,
        is_leaf=is_params,
    )
    state = state.replace(params=unravel(state.params), opt_state=opt_state)
    metrics = dict(zip(LOSS_METRICS, jnp.mean(metrics, axis=0)))
    return state, metrics | {"advantage_std": adv_std}


_metric_words = jax.jit(lambda tree: _pack(jax.tree_util.tree_map(lambda x: x[None], tree))[0])


def _host_metrics(metrics: dict) -> dict:
    """Wait for an update and copy its metrics in one transfer instead of one per value."""
    leaves, treedef = jax.tree_util.tree_flatten(metrics)
    words, out, start = np.asarray(_metric_words(metrics)), [], 0
    for x in leaves:
        part = words[start : start + x.size].reshape(x.shape)
        start += x.size
        out.append(part.view(np.float32) if x.dtype == jnp.float32 else part.astype(x.dtype))
    return jax.tree_util.tree_unflatten(treedef, out)


def make_match_train_iteration(cfg: JaxPPOConfig):
    rollout_fn = make_match_rollout_fn(cfg)

    @jax.jit
    def train_iteration(state: TrainState, env: MatchState, rng: jax.Array):
        rng, rollout_key, update_key = jax.random.split(rng, 3)
        env, transitions, last_value, stats = rollout_fn(state, env, rollout_key)
        if cfg.ppo.entropy_reward:
            bonus = entropy_reward(transitions, cfg.ppo.entropy_reward)
            transitions = transitions._replace(reward=transitions.reward + bonus)
        advantages, returns = compute_gae(
            transitions.reward,
            transitions.value,
            transitions.done,
            cfg.ppo.gamma,
            gae_lambda(cfg, state.step),
            last_value,
        )
        state, update_metrics = match_ppo_update(
            state, transitions, advantages, returns, update_key, cfg, paired_seats=True
        )
        return state, env, rng, {**stats, **update_metrics}

    return train_iteration


def _progress_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.name + ".progress.npz")


def _save_progress(checkpoint: Path, step, env: MatchState, rng: jax.Array, update: int) -> None:
    """Save what a checkpoint lacks for an identical continuation: open matches and randomness."""
    leaves = {f"env{i}": np.asarray(x) for i, x in enumerate(jax.tree_util.tree_leaves(env))}
    np.savez(_progress_path(checkpoint), step=step, rng=rng, update=update, **leaves)


def _load_progress(checkpoint: Path, step, env: MatchState):
    path = _progress_path(checkpoint)
    if not path.exists():
        raise ValueError(f"No saved progress beside this checkpoint: {path}")
    with np.load(path) as data:
        if int(data["step"]) != int(step):
            raise ValueError("The checkpoint and its progress file are from different updates")
        leaves, treedef = jax.tree_util.tree_flatten(env)
        saved = [data[f"env{i}"] for i in range(len(leaves))]
        if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(saved, leaves)):
            raise ValueError("The saved matches do not fit this config")
        env = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in saved])
        return env, jnp.asarray(data["rng"]), int(data["update"])


def match_train(
    cfg: JaxPPOConfig,
    *,
    resume: Path | None = None,
    continue_from: Path | None = None,
    snapshots: tuple[int, ...] = (),
) -> Path:
    """Train for total_updates. ``resume`` starts new matches and counts from zero, while
    ``continue_from`` goes on exactly as if the earlier run had not stopped."""
    run_dir = _create_run_dir(cfg)
    _write_json(run_dir / "config.json", asdict(cfg))
    _write_json(
        run_dir / "runtime.json",
        {
            "jax": jax.__version__,
            "device": jax.devices()[0].device_kind,
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "resume": str(resume) if resume else None,
            "continue_from": str(continue_from) if continue_from else None,
        },
    )
    metrics_path = run_dir / "metrics.jsonl"

    rng = jax.random.PRNGKey(cfg.run.seed)
    rng, init_key, reset_key = jax.random.split(rng, 3)
    state = create_match_train_state(cfg, init_key)
    if resume or continue_from:
        state = restore_checkpoint(resume or continue_from, state)
    if 0 in snapshots:
        save_checkpoint(run_dir / "update0000", state, cfg)

    env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset_key, cfg.ppo.batch_games))
    first = 0
    if continue_from:
        env, rng, first = _load_progress(continue_from, state.step, env)
    train_iteration = make_match_train_iteration(cfg)

    def save(name: str, updates: int) -> None:
        save_checkpoint(run_dir / name, state, cfg)
        _save_progress(run_dir / name, state.step, env, rng, updates)

    start = time.perf_counter()
    learner_actions_seen = first * cfg.ppo.batch_games * cfg.ppo.rollout_steps
    for update in range(first, cfg.run.total_updates):
        iter_start = time.perf_counter()
        state, env, rng, metrics = train_iteration(state, env, rng)
        metrics = _host_metrics(metrics)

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
            save(f"update{update + 1:04d}", update + 1)
        if cfg.run.checkpoint_every and (update + 1) % cfg.run.checkpoint_every == 0:
            save("latest", update + 1)

    save("latest", max(first, cfg.run.total_updates))
    return run_dir
