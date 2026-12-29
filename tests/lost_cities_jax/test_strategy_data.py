"""Check the legal position bank and its link to native evaluation."""

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.bidi import MinimalActor
from scripts.strategy_data import (
    INPUT_FIELDS,
    actor_input,
    collect,
    predict_all,
    public_rows,
)


def test_v4_bank_is_complete_ordered_and_uses_mover_view():
    rows = collect(3, 42)
    assert rows["mask"][np.arange(len(rows["game"])), rows["action"]].all()
    key = 3 * rows["game"] + rows["round"]
    assert (np.diff(key) >= 0).all()
    for k in range(9):
        idx = np.flatnonzero(key == k)
        np.testing.assert_array_equal(rows["step"][idx], np.arange(len(idx)))
        assert rows["deck_remaining"][idx[0]] == 44
        assert rows["deck_remaining"][idx[-1]] == 1 or rows["step"][idx[-1]] == 399
        np.testing.assert_array_equal(
            -np.diff(rows["deck_remaining"][idx]), rows["action"][idx[:-1]] % 6 == 0
        )
    hand = np.where(rows["loc"] == 0)[1].reshape(-1, 8)
    np.testing.assert_array_equal(hand, rows["hand"])
    assert (rows["carry"][rows["round"] == 0] == 0).all()
    assert (rows["margin"][rows["step"] == 0] == 0).all()
    assert (rows["discard"][rows["step"] == 0] == -1).all()
    i, color = np.where(rows["discard"] >= 0)
    assert len(i) and (rows["loc"][i, rows["discard"][i, color]] == 3).all()
    margin = 0
    for prefix, sign in (("", 1), ("opp_", -1)):
        length = rows[prefix + "length"]
        score = (rows[prefix + "sum"] - 20) * (1 + rows[prefix + "wagers"])
        margin += sign * ((length > 0) * score + 20 * (length >= 8)).sum(-1)
    np.testing.assert_array_equal(margin, rows["margin"])


def test_hidden_card_swap_and_prior_carry():
    # Same known hand; switch a card held by the other player with a deck card.
    decks = np.tile(np.arange(60), (2, 3, 1))
    decks[1, 0, [8, 19]] = decks[1, 0, [19, 8]]
    env = jax.vmap(op.match_reset_from)(decks, np.zeros((2, 3), dtype=int))
    rows, _ = public_rows(env)
    for name, values in rows.items():
        if name != "game":
            np.testing.assert_array_equal(values[0], values[1], err_msg=name)
    env = env._replace(carry=jnp.array([[0, 250], [90, 15]]))
    rows, expected = public_rows(env)
    x = actor_input(*(rows[k] for k in INPUT_FIELDS))
    np.testing.assert_allclose(x, expected)
    np.testing.assert_array_equal(x[:, 454], [-2, 1])

    # A synthetic actor whose slot-0 discard logit reads the carry feature.
    first = jnp.zeros((501, 1)).at[454, 0].set(1)
    output = jnp.zeros((1, 96)).at[0, 6].set(1)
    net = MinimalActor(((first, jnp.zeros(1)), (output, jnp.zeros(96))))
    mask = rows["mask"]
    pred = predict_all(net, rows, batch=1)
    obs = jax.vmap(op.match_observation)(env, rows["player"])
    direct = op.policy_logits(net, obs, mask, state=env, who=rows["player"])
    np.testing.assert_allclose(pred, jax.nn.softmax(direct), atol=1e-6)
    assert pred[1, 6] > pred[0, 6] and not pred[~np.asarray(mask)].any()
