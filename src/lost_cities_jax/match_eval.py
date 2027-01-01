"""Evaluate two match policies on identical deals from both seats."""

from __future__ import annotations

import math
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import bidi
from lost_cities_jax.match import (
    N_ROUNDS,
    MatchState,
    match_legal_action_mask,
    match_reset_from,
    match_score,
    match_step,
)
from lost_cities_jax.match_obs import (
    MATCH_OBS_DIM,
    match_critic_observation,
    pure_observation,
    with_pile_order,
)
from lost_cities_jax.match_ppo import MatchActorCritic
from lost_cities_jax.ppo import JaxPPOConfig, mask_logits
from lost_cities_jax.types import MAX_STEPS, N_CARDS

MATCH_SCAN_STEPS = N_ROUNDS * MAX_STEPS


def match_bank(seed: int, matches: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Deterministic deals and coin flips, so runs are comparable."""
    rng = np.random.default_rng(seed)
    decks = np.stack(
        [np.stack([rng.permutation(N_CARDS) for _ in range(N_ROUNDS)]) for _ in range(matches)]
    )
    coins = rng.integers(0, 2, size=(matches, N_ROUNDS))
    return jnp.asarray(decks, dtype=jnp.int8), jnp.asarray(coins, dtype=jnp.int8)


def _wilson(wins: float, games: float) -> tuple[float, float]:
    if games == 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / games
    denom = 1 + z * z / games
    centre = p + z * z / (2 * games)
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return (centre - margin) / denom, (centre + margin) / denom


def head_to_head(
    cfg: JaxPPOConfig, params_a, params_b, *, matches: int = 4096, seed: int = 20260717
) -> dict:
    """Duplicate matches between two policies: same deals, same coins, both seats.

    Every deal is played twice with the seats swapped, so deal luck cancels and
    what is left is the difference between the two policies.
    """

    decks, coins = match_bank(seed, matches)
    model = MatchActorCritic(**{**asdict(cfg.network), "bf16": False})

    @jax.jit
    def run(env: MatchState, a_seat: jax.Array):
        def body(carry, _):
            env, key = carry
            key, action_key = jax.random.split(key)
            to_move = env.round.to_move.astype(jnp.int32)
            if cfg.network.pure_mlp:
                obs = critic = jax.vmap(pure_observation)(env, to_move)
            else:
                critic = jax.vmap(match_critic_observation)(env, to_move)
                obs = critic[:, :MATCH_OBS_DIM]
            if cfg.network.pile_order:
                obs, critic = (jax.vmap(with_pile_order)(x, env.round) for x in (obs, critic))
            if cfg.network.actor == "bidi":
                obs = bidi.inputs(obs, env.carry, to_move)
            mask = jax.vmap(match_legal_action_mask)(env)
            if cfg.ppo.opening_limit is not None:
                from lost_cities_jax.opponents import restrict_openings

                mask = jax.vmap(restrict_openings, (0, 0, None))(
                    env.round, mask, cfg.ppo.opening_limit
                )

            logits_a, _ = model.apply(params_a, obs, critic)
            logits_b, _ = model.apply(params_b, obs, critic)
            logits = jnp.where((to_move == a_seat)[:, None], logits_a, logits_b)
            action = jax.random.categorical(action_key, mask_logits(logits, mask))
            env, _, _ = jax.vmap(match_step, in_axes=(0, 0))(env, action)
            return (env, key), None

        key = jax.random.fold_in(jax.random.PRNGKey(seed), a_seat[0])
        (env, _), _ = jax.lax.scan(body, (env, key), xs=None, length=MATCH_SCAN_STEPS)
        return env

    leads = []
    for seat in (0, 1):
        env = jax.vmap(match_reset_from)(decks, coins)
        final = run(env, jnp.full((matches,), seat, dtype=jnp.int32))
        totals = np.asarray(jax.vmap(match_score)(final))
        leads.append(totals[:, seat] - totals[:, 1 - seat])

    lead = np.concatenate(leads)
    games = float(lead.size)
    wins = float((lead > 0).sum())
    ties = float((lead == 0).sum())
    low, high = _wilson(wins, games)
    # One independent sample per deal, averaging both seat assignments.
    paired = np.mean(leads, axis=0)
    margin = 1.96 * paired.std(ddof=1) / math.sqrt(matches) if matches > 1 else None
    return {
        "action_selection": "sample",
        "seed": seed,
        "matches": games,
        "a_win_rate": wins / games,
        "wilson_low": low,
        "wilson_high": high,
        "ties": ties,
        "a_mean_lead": float(lead.mean()),
        "a_mean_lead_paired_ci95": (
            [float(paired.mean() - margin), float(paired.mean() + margin)]
            if margin is not None
            else None
        ),
    }
