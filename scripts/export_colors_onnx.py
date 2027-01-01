"""Export the actor of a color transformer run to ONNX for the browser."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import colors
from lost_cities_jax.match import match_legal_action_mask, match_reset, match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights
from lost_cities_jax.ppo import load_config, restore_checkpoint


def build(weights, shape, name):
    """The graph of ``colors.generic_logits`` in FP32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, constants = [], []

    def const(value, dtype=np.float32):
        constants.append(numpy_helper.from_array(np.asarray(value, dtype), f"c{len(constants)}"))
        return constants[-1].name

    def op(kind, *inputs, **attributes):
        nodes.append(helper.make_node(kind, inputs, [f"n{len(nodes)}"], **attributes))
        return nodes[-1].output[0]

    def reshape(x, *dims):
        return op("Reshape", x, const(dims, np.int64))

    def columns(x, start, stop):
        return op("Slice", x, *(const([i], np.int64) for i in (start, stop, -1)))

    def norm(x):
        square = op("ReduceMean", op("Mul", x, x), axes=[-1], keepdims=1)
        return op("Div", x, op("Sqrt", op("Add", square, const(1e-5))))

    # Token rows only rearrange the view. Column 0 of the padded view is zero, column 1 is one.
    places = colors.tokens(jnp.arange(2, colors.VIEW + 2, dtype=jnp.float32)[None])
    padded = op("Pad", "obs", const([0, 1, 0, 0], np.int64), const(1.0))
    padded = op("Pad", padded, const([0, 1, 0, 0], np.int64), const(0.0))
    h = op("MatMul", op("Gather", padded, const(places, np.int64), axis=1), const(weights["embed"]))
    heads = shape.width // shape.head
    for i in range(shape.depth):
        w = weights[f"block{i}"]
        qkv = reshape(op("MatMul", norm(h), const(w["qkv"])), -1, 6, 3, heads, shape.head)
        qkv = op("Transpose", qkv, perm=[2, 0, 3, 1, 4])
        q, k, v = (op("Gather", qkv, const(j, np.int64), axis=0) for j in range(3))
        scores = op("MatMul", q, op("Transpose", k, perm=[0, 1, 3, 2]))
        mix = op("Softmax", op("Mul", scores, const(shape.head**-0.5)), axis=-1)
        mixed = op("Transpose", op("MatMul", mix, v), perm=[0, 2, 1, 3])
        h = op("Add", h, op("MatMul", reshape(mixed, -1, 6, shape.width), const(w["out"])))
        hidden = op("Relu", op("MatMul", norm(h), const(w["up"])))
        h = op("Add", h, op("MatMul", hidden, const(w["down"])))
    out = op("MatMul", norm(h), const(weights["head"]))

    # Hand slots in card order: held cards first, ties to the lower card.
    held = op("Gather", "obs", const(np.arange(60) * 7, np.int64), axis=1)
    rank = op("Sub", op("Mul", held, const(100)), const(np.arange(60)))
    nodes.append(helper.make_node("TopK", [rank, const([8], np.int64)], ["top", "hand"], axis=1))
    moves = op("Slice", out, const([0, 0], np.int64), const([5, colors.DRAW], np.int64),
               const([1, 2], np.int64))  # fmt: skip
    moves = reshape(moves, -1, 60, 2 * colors.MOVE)
    index = op("Expand", op("Unsqueeze", "hand", const([2], np.int64)),
               const([1, 1, 2 * colors.MOVE], np.int64))  # fmt: skip
    move = reshape(op("GatherElements", moves, index, axis=1), -1, 16, colors.MOVE)
    draw = op("Gather", out, const([5, 0, 1, 2, 3, 4], np.int64), axis=1)
    draw = columns(draw, colors.DRAW, colors.DRAW + 1 + colors.RANK)
    vectors = op("Transpose", columns(draw, 1, 1 + colors.RANK), perm=[0, 2, 1])
    pair = op("MatMul", columns(move, 2, colors.MOVE), vectors)
    logits = op("Mul", pair, const(colors.RANK**-0.5))
    logits = op("Add", logits, columns(move, 0, 1))
    logits = op("Add", logits, op("Transpose", columns(draw, 0, 1), perm=[0, 2, 1]))
    same = np.repeat(np.arange(60)[:, None] // 12 + 1 == np.arange(6), 2, axis=0)
    same = reshape(op("Gather", const(same.reshape(60, 12)), "hand", axis=0), -1, 16, 6)
    logits = op("Add", logits, op("Mul", same, columns(move, 1, 2)))
    nodes.append(helper.make_node("Reshape", [logits, const([-1, 96], np.int64)], ["logits"]))

    def info(name, width):
        return [helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, width])]

    graph = helper.make_graph(nodes, name, info("obs", colors.VIEW), info("logits", 96), constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    return model


def positions(net, games=32, turns=400):
    """Views and legal moves from the actor's own games."""

    def step(env, key):
        obs = match_observation(env, env.round.to_move)
        mask = match_legal_action_mask(env)
        logits = colors.generic_logits(net.weights, obs[None], net.shape)[0]
        action = jax.random.categorical(key, jnp.where(mask, logits, -jnp.inf))
        return match_step(env, action)[0], (obs, mask, env.done)

    def play(key):
        start, moves = jax.random.split(key)
        return jax.lax.scan(step, match_reset(start), jax.random.split(moves, turns))[1]

    obs, mask, done = jax.jit(jax.vmap(play))(jax.random.split(jax.random.PRNGKey(1450), games))
    return np.asarray(obs[~done]), np.asarray(mask[~done])


def main():
    import onnxruntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="An update folder of a run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.checkpoint.parent / "config.json")
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    net = actor_weights(restore_checkpoint(args.checkpoint, state).params, cfg.network)
    if not isinstance(net, colors.ColorActor) or net.shape.uniform:
        raise SystemExit("This exporter supports only the color transformer with attention")
    net = net._replace(weights=jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), net.weights))
    model = build(jax.tree.map(np.asarray, net.weights), net.shape, args.output.stem)

    obs, mask = positions(net)
    session = onnxruntime.InferenceSession(model.SerializeToString())
    expected = colors.generic_logits(net.weights, jnp.asarray(obs), net.shape)
    actual = session.run(None, {"obs": np.asarray(obs, np.float32)})[0]
    before, after = (
        np.asarray(jax.nn.softmax(jnp.where(mask, x, -jnp.inf))) for x in (expected, actual)
    )
    error = float(np.abs(after - before).max())
    if not error <= 2e-5:
        raise SystemExit(f"Probabilities differ by {error}")
    data = model.SerializeToString()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    manifest = {
        "format": "coolrl-lost-cities-match-onnx-v1",
        "codename": args.output.stem,
        "model_file": args.output.name,
        "model_size_bytes": len(data),
        "model_sha256": hashlib.sha256(data).hexdigest(),
        "source_checkpoint": str(args.checkpoint),
        "source_config": "config.json",
        "observation_size": colors.VIEW,
        "action_size": 96,
        "actor": "color",
        **net.shape._asdict(),
        "dtype": "float32",
        "validation_positions": len(obs),
        "validation_max_probability_error": error,
        "validation_max_abs_error": float(np.abs(actual - np.asarray(expected)).max()),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
