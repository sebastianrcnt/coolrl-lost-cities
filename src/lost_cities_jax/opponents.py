"""Fixed, observation-legal opponents and paired evaluation for three-round matches."""

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import bidi, colors, deep_sets
from lost_cities_jax.card_head import (
    CardActor,
    CardIdActor,
    CardInputActor,
    SplitCardActor,
    card_delta,
    card_features,
    conditional_draw_logits,
    slot_logits,
)
from lost_cities_jax.engine import current_hand_sorted, expedition_scores
from lost_cities_jax.expert import (
    expert_action,
    expert_play_conditions,
    expert_v2_action,
    expert_v3_action,
    expert_v4_action,
)
from lost_cities_jax.expert_v5 import expert_v5_action
from lost_cities_jax.match import (
    match_legal_action_mask,
    match_reset_from,
    match_score,
    match_step_with_round,
)
from lost_cities_jax.match_eval import MATCH_SCAN_STEPS, match_bank
from lost_cities_jax.match_obs import (
    MATCH_OBS_DIM,
    match_observation,
    with_pile_order,
    with_thermometers,
)
from lost_cities_jax.ppo import mask_logits
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    HAND_SIZE,
    N_CARDS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
    PLAY,
)

DEFAULT_BOTS = ("discard", "racer", "staller")
SERIES_BOTS = (*DEFAULT_BOTS, "expert")
GREEDY_BOTS = (*SERIES_BOTS, "expert2", "expert3", "expert3_no_delay", "expert4")
BOTS = (*GREEDY_BOTS, "expert5")
FIELDS = (
    "length",
    "forced",
    "opened",
    "negative",
    "turns",
    "plays",
    "deck",
    "points",
    "rival",
    "rival_opened",
    "rival_plays",
    "rival_deck",
    "rival_first5_plays",
    "rival_first10_plays",
    "rival_initial_discards",
    "rival_negative",
    "early_high_available",
    "early_high_played",
    "rival_early_high_available",
    "rival_early_high_played",
)


def bot_action(mask, bot):
    """Pick placement first so changing the draw rule cannot change it."""
    options = mask.reshape(HAND_SIZE, N_PLACE_TYPES, N_DRAW_SOURCES)
    can_play = options[:, PLAY, 0]
    slot = jnp.argmax(can_play)
    placement = jnp.where((bot != 0) & can_play.any(), slot * N_PLACE_TYPES + PLAY, DISCARD)
    piles = options.reshape(-1, N_DRAW_SOURCES)[placement, 1:]
    source = jnp.where((bot == 2) & piles.any(), 1 + jnp.argmax(piles), 0)
    return placement * N_DRAW_SOURCES + source


def opponent_actions(boards, masks, bot):
    """Dispatch once per batch. Expert also needs the visible game state."""
    if BOTS[bot] == "expert5":
        return search_actions(boards, masks.any(-1))
    if BOTS[bot] == "expert4":
        return jax.vmap(expert_v4_action)(boards)
    if BOTS[bot] in ("expert3", "expert3_no_delay"):
        delay = BOTS[bot] == "expert3"
        return jax.vmap(lambda board: expert_v3_action(board, delay_high=delay))(boards)
    if BOTS[bot] == "expert2":
        return jax.vmap(expert_v2_action)(boards)
    if BOTS[bot] == "expert":
        return jax.vmap(expert_action)(boards)
    return jax.vmap(bot_action, (0, None))(masks, bot)


def search_actions(boards, active):
    """Batch live V5 turns first, bounding temporary rollout memory."""
    size = len(active)
    width = min(128, size)
    order = jnp.argsort(~active)

    def chunk(i, result):
        # dynamic_slice clamps a partial final block. Overlapping moves are deterministic.
        ids = jax.lax.dynamic_slice_in_dim(order, i * width, width)
        selected = jax.tree.map(lambda a: a[ids], boards)
        return result.at[ids].set(jax.vmap(expert_v5_action)(selected))

    batches = (active.sum() + width - 1) // width
    moves = jax.lax.fori_loop(0, batches, chunk, jnp.zeros(size, dtype=jnp.int32))
    return jnp.where(active, moves, 0)


class PileOrderActor(NamedTuple):
    """An actor trained with ``NetworkConfig.pile_order``."""

    base: tuple


class ThermometerActor(NamedTuple):
    """An MLP actor trained with ``NetworkConfig.thermometers``."""

    base: tuple


def actor_weights(params, network=None):
    """Policy half of a JAX checkpoint. Transformers also need their NetworkConfig."""
    if network is not None and network.pile_order:
        plain = dataclasses.replace(network, pile_order=False)
        return PileOrderActor(actor_weights(params, plain))
    if network is not None and network.thermometers:
        plain = dataclasses.replace(network, thermometers=False)
        return ThermometerActor(actor_weights(params, plain))
    layers = params["params"]
    if "colors" in layers:
        if network is None:
            raise ValueError("Transformer checkpoints need their network config")
        shape = colors.Shape(
            network.color_width,
            network.color_depth,
            uniform=network.color_uniform,
            ffn=network.color_ffn,
        )
        return colors.ColorActor(layers["colors"], shape)
    if "bidi" in layers:
        if network is None:
            raise ValueError("Transformer checkpoints need their network config")
        return bidi.BidiActor(
            layers["bidi"], bidi.Shape(depth=network.bidi_depth, norm=network.bidi_norm)
        )
    depth = network.num_layers if network is not None else 3
    base = tuple(
        (layers[f"Dense_{i}"]["kernel"], layers[f"Dense_{i}"]["bias"]) for i in range(depth + 1)
    )
    if network is not None and network.pure_mlp:
        # The arena uses the CUDA layout. Drop the JAX-only alignment zeros.
        kernel, bias = base[0]
        return bidi.MinimalActor(((kernel[:MATCH_OBS_DIM], bias), *base[1:]))
    return CardActor(base, layers["card_head"]) if "card_head" in layers else base


def policy_logits(net, x, mask, *, state=None, who=None):
    if isinstance(net, PileOrderActor):
        if state is None:
            raise ValueError("Pile-order actors need the match state")
        x = jax.vmap(with_pile_order)(x, state.round)
        return policy_logits(net.base, x, mask, state=state, who=who)
    if isinstance(net, ThermometerActor):
        return policy_logits(net.base, with_thermometers(x), mask)
    if isinstance(net, deep_sets.SetsActor):
        return mask_logits(deep_sets.logits(net.weights, x), mask)
    if isinstance(net, colors.ColorActor):
        return mask_logits(colors.logits(net.weights, x, net.shape), mask)
    if isinstance(net, (bidi.BidiActor, bidi.MinimalActor)):
        if state is None or who is None:
            raise ValueError("Minimal actors need match state and viewer for prior-round scores")
        x = bidi.minimal_features(x, state.carry, who)
        if isinstance(net, bidi.BidiActor):
            return mask_logits(bidi.logits(net.weights, x, shape=net.shape), mask)
        net = net.base
    delta = 0.0
    card_obs = None
    if isinstance(net, CardIdActor):
        card_obs = x
        net = net.base
    if isinstance(net, CardInputActor):
        x = jnp.concatenate([x, card_features(x).reshape(*x.shape[:-1], 128)], axis=-1)
        net = net.base
    split = isinstance(net, SplitCardActor)
    if isinstance(net, (CardActor, SplitCardActor)):
        delta = card_delta(net.head, x)
        net = net.base
    for k, b in net[:-1]:
        x = jax.nn.relu(x @ k + b)
    logits = x @ net[-1][0] + net[-1][1]
    if split:
        logits = conditional_draw_logits(logits, mask)
    logits = logits + delta
    if card_obs is not None:
        logits = slot_logits(card_obs, logits)
    return mask_logits(logits, mask)


def paired_bank(seed, n):
    env = jax.vmap(match_reset_from)(*match_bank(seed, n))
    return jax.tree.map(lambda x: jnp.concatenate([x, x]), env), jnp.repeat(jnp.arange(2), n)


def high_card_decision(hand, mask, action):
    """Was any 8, 9 or 10 playable? Was one actually played (not discarded)?"""
    stride = N_PLACE_TYPES * N_DRAW_SOURCES
    high = (hand < N_CARDS) & (hand % CARDS_PER_COLOR >= 9)
    available = (high & mask[::stride]).any()
    played = high[action // stride] & (action // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY)
    return available, played


def break_stall(action, idle, threshold):
    """Keep placement, taking the deck card instead of a discard after a dry spell."""
    return jnp.where(idle >= threshold, action - action % N_DRAW_SOURCES, action)


def restrict_openings(board, mask, limit):
    """Restrict only first placements. Zero selects Expert's opening conditions."""
    hand = current_hand_sorted(board)
    color, slot = divmod(hand, CARDS_PER_COLOR)
    rank = jnp.where(slot < 3, 0, slot - 1)
    top = board.col_top[board.to_move, color]
    opened = board.col_len[board.to_move] > 0
    playable = (rank > top) | ((rank == 0) & (top == 0))
    _, _, eligible = expert_play_conditions(color, rank, playable, opened, N_CARDS - board.draw_ptr)
    allowed = opened[color] | jnp.where(limit == 0, eligible, opened.sum() < limit)
    options = mask.reshape(HAND_SIZE, N_PLACE_TYPES, N_DRAW_SOURCES)
    return options.at[:, PLAY, :].set(options[:, PLAY, :] & allowed[:, None]).reshape(-1)


@jax.jit(static_argnames=("bot",))
def evaluate(net, initial, seats, bot, key, threshold=None, *, temperature=1.0, opening_limit=None):
    n = len(seats)
    idx = jnp.arange(n)

    def step(carry):
        t, env, counts, history, idle = carry
        active = ~env.done
        who = env.round.to_move.astype(jnp.int32)
        own = active & (who == seats)
        mask = jax.vmap(match_legal_action_mask)(env)
        policy_mask = mask
        if opening_limit is not None:
            policy_mask = jax.vmap(restrict_openings, (0, 0, None))(env.round, mask, opening_limit)
        logits = policy_logits(
            net, jax.vmap(match_observation)(env, who), policy_mask, state=env, who=who
        )
        # Zero is the deterministic control for temperature experiments only.
        choice = jax.lax.cond(
            temperature == 0,
            lambda: jnp.argmax(logits, axis=-1),
            lambda: jax.random.categorical(jax.random.fold_in(key, t), logits / temperature),
        )
        if threshold is not None:
            choice = break_stall(choice, idle, threshold)
        if BOTS[bot] == "expert5":
            other = search_actions(env.round, active & ~own)
        else:
            other = opponent_actions(env.round, mask, bot)
        act = jnp.where(own, choice, other)
        after, _, _, board = jax.vmap(match_step_with_round)(env, act)
        ended = active & board.done
        rival = active & ~own
        played = act // N_DRAW_SOURCES % N_PLACE_TYPES == PLAY
        previous = env.round.step_count - counts[:, 0]
        hands = jax.vmap(current_hand_sorted)(env.round)
        available, high_play = jax.vmap(high_card_decision)(hands, mask, act)
        early = own & (counts[:, 0] < 10)
        rival_early = rival & (previous < 10)
        counts += jnp.stack(
            [
                own,
                own & played,
                own & (act % N_DRAW_SOURCES == 0),
                rival & played,
                rival & (act % N_DRAW_SOURCES == 0),
                rival & played & (previous < 5),
                rival & played & (previous < 10),
                rival & ~played & (counts[:, 3] == 0),
                early & available,
                early & high_play,
                rival_early & available,
                rival_early & high_play,
            ],
            1,
        )
        scores = jax.vmap(expedition_scores)(board)
        row = jnp.stack(
            [
                board.step_count,
                board.draw_ptr < N_CARDS,
                (board.col_len[idx, seats] > 0).sum(1),
                (scores[idx, seats] < 0).sum(1),
                *counts[:, :3].T,
                scores[idx, seats].sum(1),
                scores[idx, 1 - seats].sum(1),
                (board.col_len[idx, 1 - seats] > 0).sum(1),
                *counts[:, 3:8].T,
                (scores[idx, 1 - seats] < 0).sum(1),
                *counts[:, 8:].T,
            ],
            1,
        ).astype(jnp.int32)
        history += jnp.where(
            (ended[:, None] & (env.round_idx[:, None] == jnp.arange(3)))[:, :, None],
            row[:, None, :],
            0,
        )
        idle = jnp.where(ended | (act % N_DRAW_SOURCES == 0), 0, idle + 1)
        return t + 1, after, jnp.where(ended[:, None], 0, counts), history, idle

    _, final, _, history, _ = jax.lax.while_loop(
        lambda c: (c[0] < MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (
            0,
            initial,
            jnp.zeros((n, 12), jnp.int32),
            jnp.zeros((n, 3, len(FIELDS)), jnp.int32),
            jnp.zeros(n, jnp.int32),
        ),
    )
    scores = jax.vmap(match_score)(final)
    return history, scores[idx, seats] - scores[idx, 1 - seats], final.done.all()


def paired_estimate(values):
    means = np.asarray(values).reshape(2, -1).mean(0)
    if len(means) < 2:
        raise ValueError("At least two deals are required")
    return [float(means.mean()), float(1.96 * means.std(ddof=1) / np.sqrt(len(means)))]


def summarize(history, lead):
    data = dict(zip(FIELDS, np.moveaxis(history, -1, 0), strict=True))
    np.testing.assert_array_equal((data["points"] - data["rival"]).sum(1), lead)
    assert np.all((data["length"] >= 44) & (data["length"] <= 400))
    rival_turns = data["length"] - data["turns"]
    assert np.all((rival_turns >= 10) & (data["rival_plays"] <= rival_turns))
    for n in (5, 10):
        np.testing.assert_array_equal(
            data["rival_initial_discards"] >= n, data[f"rival_first{n}_plays"] == 0
        )
    for prefix in ("", "rival_"):
        available = data[prefix + "early_high_available"]
        played = data[prefix + "early_high_played"]
        assert np.all((0 <= played) & (played <= available) & (available <= 10))
    return dict(
        early_high=float(data["early_high_played"].mean()),
        rival_early_high=float(data["rival_early_high_played"].mean()),
        rival_discard=float(1 - data["rival_plays"].sum() / rival_turns.sum()),
        rival_first5_discard=float(1 - data["rival_first5_plays"].mean() / 5),
        rival_after10_discard=float(
            1 - (data["rival_plays"] - data["rival_first10_plays"]).sum() / (rival_turns - 10).sum()
        ),
        rival_no_open=float((data["rival_opened"] == 0).mean()),
        rival_deck=float(data["rival_deck"].sum() / rival_turns.sum()),
        rival_negative=float(data["rival_negative"].mean()),
        lead=paired_estimate(lead),
        win=float((lead > 0).mean()),
        draw=int((lead == 0).sum()),
        no_open=int((data["opened"] == 0).sum()),
        opened=float(data["opened"].mean()),
        rival_opened=float(data["rival_opened"].mean()),
        rival_five=float((data["rival_opened"] == 5).mean()),
        five=float((data["opened"] == 5).mean()),
        negative=float(data["negative"].mean()),
        forced=int(data["forced"].sum()),
        length=float(data["length"].mean()),
        play=float(data["plays"].sum() / data["turns"].sum()),
        deck=float(data["deck"].sum() / data["turns"].sum()),
        points=float(data["points"].sum(1).mean()),
        rival=float(data["rival"].sum(1).mean()),
    )
