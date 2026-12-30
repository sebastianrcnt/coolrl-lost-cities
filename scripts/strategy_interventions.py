"""Paired public decisions reconstructed through the full three-round engine.

See the --tempo entry point in scripts/strategy_score.sh. Both experiments
replay witnessed deals and card identities, checking every historical move
before scoring any intervention. All actor inputs come from the replay.
"""

import csv
import json
from pathlib import Path

import numpy as np

from scripts.strategy_advanced import _late, _rank


def tempo_pairs(data, target):
    """Choose witnessed carries for +target and -target on identical boards.

    A donor supplies both of its completed rounds. Reuse the target's deal
    and legal action prefix in round three. This yields a valid history
    because deals are independent, the starter seat is unchanged, and banked
    scores never affect legality within a round. The first player always
    has a positive carry in non-tied donors. Keep both carries unclipped.
    """
    if target <= 0:
        raise ValueError("Target lead must be positive")
    step, player = data["step"], data["player"]
    final = data["round"] == 2
    source = final & (step == 0) & (data["carry"] > 0) & (data["carry"] <= 150)
    bank = {(int(player[i]), int(data["carry"][i])): i for i in np.flatnonzero(source)}
    pairs = []
    for i in np.flatnonzero(_late(data)):
        starter = int(player[i]) ^ (int(step[i]) % 2)
        sign = 1 if player[i] == starter else -1
        margin = int(data["margin"][i])
        ahead, behind = target - margin, -target - margin
        a, b = bank.get((starter, sign * ahead)), bank.get((starter, sign * behind))
        if a is not None and b is not None:
            pairs.append((i, ahead, behind, a, b))
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 5)


def denial_pairs(data):
    """Find blocked numbers whose opponent threshold can legally cross them.

    A replacement for the last opposing number must be unseen or unchanged,
    in the same color, and higher than every earlier opposing number.
    A fourth column flags rows admitting a +3 non-crossing control.
    """
    hand = data["hand"]
    color, rank = hand // 12, _rank(hand)
    own = np.take_along_axis(data["top"], color, 1)
    opp = np.take_along_axis(data["opp_top"], color, 1)
    time = (data["deck_remaining"] >= 3) & (data["step"] <= 396)
    eligible = (rank > 2) & (own > rank) & (opp > 0) & time[:, None]
    pairs = []
    for i, j in zip(*np.nonzero(eligible), strict=True):
        start = 12 * int(color[i, j])
        card = int(hand[i, j])
        old = start + int(opp[i, j]) + 1
        loc = data["loc"][i]
        if loc[old] != 2:
            raise ValueError("Missing opponent top")
        if np.any(loc[card - 1 : old] == 2):
            continue
        if any(x != old and loc[x] != 6 for x in (card - 1, card + 1)):
            continue
        control = rank[i, j] <= 7 and (card + 3 == old or loc[card + 3] == 6)
        pairs.append((i, j, old, int(control)))
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 4)


def _prefix(data, row, donor, old, new, starts):
    """Return actions of full prior rounds followed by remapped current plies."""
    bank = data["action"][starts[data["game"][donor]] : donor]
    prefix = slice(row - data["step"][row], row)
    move = data["action"][prefix]
    if old != new:
        hand = data["hand"][prefix]
        mapped = np.where(hand == old, new, np.where(hand == new, old, hand))
        card = mapped[np.arange(len(move)), move // 12]
        slot = (mapped < card[:, None]).sum(1)
        move = 12 * slot + move % 12
    return np.concatenate((bank, move))


def _replay_batch(decks, coins, moves):
    import jax
    import jax.numpy as jnp
    from lost_cities_jax.match import match_legal_action_mask, match_reset_from, match_step
    from scripts.strategy_data import public_rows

    def replay(deck, coin, actions):
        def apply(state, a):
            # The engine treats -1 padding as a no-op.
            valid = (a == -1) | ((a >= 0) & (a < 96) & match_legal_action_mask(state)[a])
            return match_step(state, a)[0], valid

        return jax.lax.scan(apply, match_reset_from(deck, coin), actions)

    env, valid = jax.vmap(replay)(decks, coins, moves)
    return public_rows(env, include_obs=True)[0], valid.all() & ~jnp.any(env.done)


def reconstruct(data, orders, row, *, donors=None, carry=None, swaps=None):
    """Verify a modified game history before using its recomputed public inputs."""
    import jax

    if not len(row):
        raise ValueError("No eligible paired positions")
    rounds = data["round"][row]
    game = data["game"][row]
    index = np.arange(len(row))
    decks, coins = [x[game].copy() for x in orders]
    if donors is None:
        donors = row - data["step"][row]
        carry = data["carry"][row]
    else:
        # All donor prefixes end immediately before the third deal.
        previous = data["game"][donors]
        decks[:, :2], coins[:, :2] = [x[previous, :2] for x in orders]
    loc = data["loc"][row].copy()
    margin = data["margin"][row].copy()
    if swaps is None:
        old = new = np.zeros(len(row), dtype=np.int32)
    else:
        old, new = swaps
        selected = decks[index, rounds]
        decks[index, rounds] = np.where(
            selected == old[:, None],
            new[:, None],
            np.where(selected == new[:, None], old[:, None], selected),
        )
        loc[index, old], loc[index, new] = loc[index, new], loc[index, old]
        margin -= (new - old) * (1 + data["opp_wagers"][row, old // 12])
    np.testing.assert_array_equal(np.sort(decks), np.broadcast_to(np.arange(60), decks.shape))
    games, starts = np.unique(data["game"], return_index=True)
    np.testing.assert_array_equal(games, np.arange(len(games)))
    paths = [_prefix(data, *args, starts) for args in zip(row, donors, old, new, strict=True)]
    moves = np.full((len(row), max(map(len, paths))), -1, dtype=np.int32)
    for i, path in enumerate(paths):
        moves[i, : len(path)] = path
    actual, valid = jax.jit(_replay_batch)(decks, coins, moves)
    if not valid:
        raise ValueError("Illegal move or finished match in reconstructed history")
    actual = {k: np.asarray(v) for k, v in actual.items()}
    for key in (
        "hand",
        "mask",
        "player",
        "round",
        "step",
        "deck_remaining",
        "discard",
        "top",
        "length",
        "wagers",
        "sum",
        "opp_length",
        "opp_wagers",
    ):
        np.testing.assert_array_equal(actual[key], data[key][row], err_msg=key)
    np.testing.assert_array_equal(actual["loc"], loc)
    np.testing.assert_array_equal(actual["margin"], margin)
    np.testing.assert_array_equal(actual["carry"], carry)
    return actual


def _cluster_se(diff, game):
    """SE of a state mean, clustering repeated states by source match."""
    _, group = np.unique(game, return_inverse=True)
    residuals = np.bincount(group, weights=diff - diff.mean())
    n = len(residuals)
    if n < 2:
        return None
    return float(np.linalg.norm(residuals) * np.sqrt(n / (n - 1)) / len(diff))


def _effect(diff, game):
    return dict(
        delta=float(diff.mean()),
        abs_delta=float(np.abs(diff).mean()),
        delta_se=_cluster_se(diff, game) if game is not None else None,
    )


def tempo_response(prob, game=None):
    """First half of rows are ahead, second half behind, in matched order."""
    if prob.ndim != 2 or not len(prob) or len(prob) % 2 or prob.shape[1] != 96:
        raise ValueError("Expected pairs of 96-action distributions")
    ahead, behind = np.split(np.asarray(prob, dtype=np.float64), 2)
    a, b = ahead[:, ::6].sum(1), behind[:, ::6].sum(1)
    return dict(
        stock_ahead=float(a.mean()),
        stock_behind=float(b.mean()),
        **_effect(a - b, game),
        tv=float(np.abs(ahead - behind).sum(1).mean() / 2),
    )


def denial_response(prob, pairs, game):
    """Aggregate the discard probability for a specific card, then each state."""
    row, slot, _, control = pairs.T
    subset = np.flatnonzero(control)
    p = np.asarray(prob, dtype=np.float64).reshape(-1, 8, 2, 6)
    ids = np.concatenate((slot, slot, slot[subset]))
    discard = p[np.arange(len(ids)), ids, 1].sum(1)
    low, high, extra = np.split(discard, [len(row), 2 * len(row)])
    for name, states, a, b in (
        ("cross", row, low, high),
        ("cross_subset", row[subset], low[subset], high[subset]),
        ("blocked_subset", row[subset], high[subset], extra),
    ):
        if not len(states):
            continue
        unique, group, n = np.unique(states, return_inverse=True, return_counts=True)
        left = np.bincount(group, weights=a) / n
        right = np.bincount(group, weights=b) / n
        threshold = threshold_se = None
        if name == "cross_subset":
            # Each rank shift adds 2 times the same wager multiplier.
            control_response = np.bincount(group, weights=extra) / n - right
            excess = right - left - control_response
            threshold = float(excess.mean())
            threshold_se = _cluster_se(excess, game[unique])
        yield dict(
            condition=name,
            n_pairs=len(states),
            n_states=len(unique),
            n_games=len(np.unique(game[unique])),
            discard_low=float(left.mean()),
            discard_high=float(right.mean()),
            **_effect(right - left, game[unique]),
            threshold_delta=threshold,
            threshold_se=threshold_se,
        )


def _policies(root, digest, positions, lambdas, updates):
    from lost_cities_jax.bidi import MinimalActor
    from lost_cities_jax.native import load_native
    from scripts.strategy_data import check_native, predict_all, sha256

    mask = positions["mask"]
    for name, prob in (
        ("uniform", mask / mask.sum(1, keepdims=True)),
        ("v4", np.eye(96)[positions["action"]]),
    ):
        yield {"model": name, "lambda": "", "update": ""}, prob
    for lam in lambdas:
        for update in updates:
            meta = json.loads((root / f"d{lam}-{update}.json").read_text())
            checkpoint = Path(meta["checkpoint"])
            if meta["positions_sha256"] != digest:
                raise ValueError("Mismatched position data")
            if meta["checkpoint_sha256"] != sha256(checkpoint):
                raise ValueError("Mismatched checkpoint")
            config = (checkpoint.parent / "config.log").read_text().splitlines()[0]
            fields = dict(item.split("=") for item in config.split())
            if not np.isclose(float(fields["gae_lambda"]), lam / 100):
                raise ValueError("Wrong seed or lambda")
            net, step = load_native(checkpoint)
            raw = checkpoint.read_bytes()
            if int.from_bytes(raw[32:36], "little") != int(fields["seed"]):
                raise ValueError("Wrong training seed")
            if raw[:8] != b"LCPPO00P" or not isinstance(net, MinimalActor) or step != 128 * update:
                raise ValueError("Wrong checkpoint architecture or update")
            prob = predict_all(net, positions)
            check_native(raw, positions, prob)
            key = {"model": "D", "lambda": f"{lam / 100:.2f}", "update": update}
            yield key, prob


def _write(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)


def paired_report(root, output, lambdas, updates, denial_output=None, *, policies=_policies):
    """Check reconstructed pairs using the supplied policies or the original D suite."""
    from lost_cities_jax.match_eval import match_bank
    from scripts.strategy_data import sha256

    path = root / "positions.npz"
    digest = sha256(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["sha256"] != digest:
        raise ValueError("Unexpected position data")
    with np.load(path) as saved:
        data = dict(saved)
    orders = tuple(map(np.asarray, match_bank(meta["seed"], meta["matches"])))
    table = []
    for target in (10, 30):
        row, ahead, behind, a, b = tempo_pairs(data, target).T
        game = data["game"][row]
        summary = dict(target=target, n_states=len(row), n_games=len(np.unique(game)))
        positions = reconstruct(
            data,
            orders,
            np.tile(row, 2),
            donors=np.concatenate((a, b)),
            carry=np.concatenate((ahead, behind)),
        )
        np.testing.assert_array_equal(
            positions["margin"] + positions["carry"], np.repeat([target, -target], len(row))
        )
        for key, prob in policies(root, digest, positions, lambdas, updates):
            table.append({**key, **summary, **tempo_response(prob, game)})
        print(f"Tempo ±{target}: {2 * len(row)} verified public positions")
    _write(output, table)
    if denial_output is None:
        return
    pairs = denial_pairs(data)
    row, slot, old, control = pairs.T
    card = data["hand"][row, slot]
    subset = np.flatnonzero(control)
    combined = np.concatenate((row, row, row[subset]))
    swaps = (
        np.concatenate((old, old, old[subset])),
        np.concatenate((card - 1, card + 1, card[subset] + 3)),
    )
    positions = reconstruct(data, orders, combined, swaps=swaps)
    focus = np.concatenate((slot, slot, slot[subset]))
    hand_id = positions["hand"][np.arange(len(combined)), focus]
    top = positions["opp_top"][np.arange(len(combined)), hand_id // 12]
    np.testing.assert_array_equal(top, _rank(swaps[1]))
    table = []
    for key, prob in policies(root, digest, positions, lambdas, updates):
        for stats in denial_response(prob, pairs, data["game"]):
            table.append({**key, **stats})
    print(f"Denial: {len(combined)} verified public positions")
    _write(denial_output, table)
