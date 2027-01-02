"""Compact PPO stack for the JAX Lost Cities engine."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
import yaml
from flax.training import train_state

NEG_INF = -1.0e9


@dataclass
class RunConfig:
    experiment_name: str = "borealis"
    seed: int = 20260715
    total_updates: int = 1000
    log_every: int = 1
    checkpoint_every: int = 10
    artifact_root: str = "runs"


@dataclass
class NetworkConfig:
    hidden_size: int = 512
    num_layers: int = 3
    card_head: str = "none"
    bf16: bool = False
    actor: str = "mlp"  # "bidi": card transformer, "color": color-token transformer
    bidi_depth: int = 1
    bidi_norm: int = 1  # 0 post, 1 pre, 2 pre with a final RMSNorm
    color_width: int = 128
    color_depth: int = 2
    color_uniform: bool = False  # ablation: tokens average each other equally
    color_ffn: int = 2  # hidden width of the per-token MLP, in token widths
    critic: str = "mlp"  # "color": color-token transformer of the default size
    critic_readout: str = "mean"  # color critic: "mean" or "pool"
    pile_order: bool = False  # show how deep each discarded card lies
    thermometers: bool = False  # MLP actor: append "at least k" columns
    critic_thermometers: bool = False  # the same columns for the critic
    pure_mlp: bool = False  # same 426 visible channels for both trunks


@dataclass
class PPOHyperConfig:
    batch_games: int = 512
    rollout_steps: int = 256
    gamma: float = 1.0
    gae_lambda: float = 0.97
    gae_lambda_end: float | None = None  # reached linearly between the two updates below
    gae_lambda_from: int = 0
    gae_lambda_to: int = 0
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    entropy_coef_end: float | None = None  # reached linearly at run.total_updates
    # Magnetic mirror descent: weight of KL(new policy, policy that played) in the loss.
    kl_coef: float = 0.0
    # Pay each move's policy entropy, times this, to the mover and charge it to the rival. In
    # units of the reward. The entropy of the current move joins the loss at the same price.
    entropy_reward: float = 0.0
    # The same price in the loss alone, so that values ignore later entropy
    entropy_price: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3.0e-4
    learning_rate_end: float | None = None  # reached linearly at run.total_updates
    epochs: int = 4
    minibatches: int = 32
    opening_limit: int | None = None
    # Training only: drop a match once a round lasts this many plies. The critic's value
    # stands in for the rest, so stalling is neither rewarded nor punished.
    round_cut: int | None = None
    # Training only: the last ``start_games`` games begin each new match at a random position
    # of the ``starts`` file from scripts/bonus_starts.py.
    starts: str | None = None
    start_games: int = 0


@dataclass
class RewardConfig:
    terminal_scale: float = 50.0
    mode: str = "dense_margin"


@dataclass
class SearchConfig:
    simulations: int = 0  # disabled for ordinary PPO
    max_depth: int = 8
    c_puct: float = 1.5


@dataclass
class JaxPPOConfig:
    run: RunConfig = field(default_factory=RunConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    ppo: PPOHyperConfig = field(default_factory=PPOHyperConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ismcts: SearchConfig = field(default_factory=SearchConfig)


class TrainState(train_state.TrainState):
    pass


class EpisodeEnd(NamedTuple):
    """Per-step episode-completion records emitted by the rollout scan.

    With in-scan auto-reset an env slot hosts several episodes per rollout, so
    ``final_env`` is mid-episode and summing rewards over the scan axis mixes
    episodes. Every field here is masked by ``done``: read it only where
    ``done`` is set.
    """

    done: jax.Array
    episode_return: jax.Array
    length: jax.Array
    opened_colors: jax.Array
    positive_expeditions: jax.Array
    hit_max_steps: jax.Array


def load_config(path: str | Path | None = None) -> JaxPPOConfig:
    data: dict = {}
    if path is not None:
        with Path(path).open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            msg = f"config root must be a mapping: {path}"
            raise ValueError(msg)
        data = loaded
    cfg = JaxPPOConfig()
    return JaxPPOConfig(
        run=RunConfig(**{**asdict(cfg.run), **data.get("run", {})}),
        network=NetworkConfig(**{**asdict(cfg.network), **data.get("network", {})}),
        ppo=PPOHyperConfig(**{**asdict(cfg.ppo), **data.get("ppo", {})}),
        reward=RewardConfig(**{**asdict(cfg.reward), **data.get("reward", {})}),
        ismcts=SearchConfig(**data.get("ismcts", {})),
    )


def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    gamma: float,
    gae_lambda: float,
    last_value: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """GAE over a rollout that may end mid-episode.

    ``last_value`` is V(s_T) for the state the scan stopped on. Episodes that
    are cut by the rollout boundary bootstrap from it; leaving it at zero would
    tell the critic every truncated episode is worth nothing.
    """

    if last_value is None:
        last_value = jnp.zeros_like(values[-1])

    def body(carry, x):
        next_value, next_advantage = carry
        reward, value, done = x
        nonterminal = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * next_value * nonterminal - value
        advantage = delta + gamma * gae_lambda * nonterminal * next_advantage
        return (value, advantage), advantage

    init = (last_value, jnp.zeros_like(values[-1]))
    _, advantages_rev = jax.lax.scan(body, init, (rewards[::-1], values[::-1], dones[::-1]))
    advantages = advantages_rev[::-1]
    return advantages, advantages + values


def mask_logits(logits: jax.Array, legal_mask: jax.Array) -> jax.Array:
    return jnp.where(legal_mask, logits, NEG_INF)


def action_log_prob(masked_logits: jax.Array, action: jax.Array) -> jax.Array:
    log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
    return jnp.take_along_axis(log_probs, action[:, None], axis=-1)[:, 0]


def categorical_entropy(masked_logits: jax.Array) -> jax.Array:
    log_probs = jax.nn.log_softmax(masked_logits, axis=-1)
    probs = jnp.exp(log_probs)
    return -jnp.sum(jnp.where(probs > 0, probs * log_probs, 0.0), axis=-1)


def masked_mean(values: jax.Array, weights: jax.Array) -> jax.Array:
    return jnp.sum(values * weights) / jnp.maximum(jnp.sum(weights), 1.0)


def _broadcast_done(done: jax.Array, leaf: jax.Array) -> jax.Array:
    shape = done.shape + (1,) * (leaf.ndim - 1)
    return done.reshape(shape)


def save_checkpoint(path: Path, state: TrainState, cfg: JaxPPOConfig) -> None:
    del cfg
    path = path.resolve()
    if path.exists():
        shutil.rmtree(path)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(path, state, force=True)


def restore_checkpoint(path: Path, state: TrainState) -> TrainState:
    # Explicit restore_args keep per-leaf shardings; the bare item= form loses
    # them on this orbax version and fails with "sharding ... Got None".
    restore_args = ocp.checkpoint_utils.construct_restore_args(state)
    return ocp.PyTreeCheckpointer().restore(path.resolve(), item=state, restore_args=restore_args)


def _create_run_dir(cfg: JaxPPOConfig) -> Path:
    timestamp = time.strftime("%Y-%m-%d_%H%M%S")
    root = Path(cfg.run.artifact_root).resolve()
    run_dir = root / f"{timestamp}_{_slugify(cfg.run.experiment_name)}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, data: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")


def _slugify(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in value).strip("-")
