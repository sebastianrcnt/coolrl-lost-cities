"""Export a Pure MLP actor and critic to one ONNX file for hints and reviews in the browser.

Both saw only the seat's public view in training. The inputs are the 426 columns of
``pureObservation`` in ``web/src/model/lan.ts``."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from export_web_collection import validation_positions
from serve_card_lan import load_analyst

from lost_cities_jax.native import load_native, load_pure_critic

COLUMNS = np.r_[:421, 422, 454, 464:467]
SCALE = 50.0  # The training reward is the change in score margin divided by 50


def main():
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=3000)
    args = parser.parse_args()
    nodes, constants = [], []
    parts = {"logits": load_native(args.checkpoint)[0].base}
    parts["values"] = load_pure_critic(args.checkpoint)
    for name, layers in parts.items():
        x = "obs"
        for i, (kernel, bias) in enumerate(layers):
            kernel, bias = np.asarray(kernel), np.asarray(bias)
            kernel = kernel[COLUMNS] if i == 0 else kernel
            last = i == len(layers) - 1
            if last and name == "values":
                kernel, bias = kernel * SCALE, bias * SCALE
            names = f"{name}.{i}.weight", f"{name}.{i}.bias"
            constants += [
                numpy_helper.from_array(v.astype(np.float32), n)
                for v, n in zip((kernel, bias), names, strict=True)
            ]
            y = name if last else f"{name}.{i}"
            nodes.append(helper.make_node("Gemm", [x, *names], [y]))
            if not last:
                x = f"{y}.relu"
                nodes.append(helper.make_node("Relu", [y], [x]))

    def info(name, width):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [None, width])

    outputs = [info("logits", 96), info("values", 1)]
    graph = helper.make_graph(
        nodes, args.output.stem, [info("obs", len(COLUMNS))], outputs, constants
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString()

    obs = validation_positions()[0][:, COLUMNS].astype(np.float32)
    logits, values = onnxruntime.InferenceSession(data).run(None, {"obs": obs})
    analyze = load_analyst(args.checkpoint, args.updates)
    expected = [analyze(obs[i : i + 16]) for i in range(0, len(obs), 16)]
    errors = {
        "validation_max_logit_error": logits - np.concatenate([e["logits"] for e in expected]),
        "validation_max_point_error": values[:, 0]
        - np.concatenate([e["values"] for e in expected]),
    }
    errors = {name: float(np.abs(error).max()) for name, error in errors.items()}
    if not max(errors.values()) <= 1e-3:
        raise SystemExit(f"Outputs differ: {errors}")
    args.output.write_bytes(data)
    manifest = {
        "format": "coolrl-lost-cities-analyst-onnx-v1",
        "model_file": args.output.name,
        "model_size_bytes": len(data),
        "model_sha256": hashlib.sha256(data).hexdigest(),
        "source_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "updates": args.updates,
        "observation_size": len(COLUMNS),
        "dtype": "float32",
        "validation_positions": len(obs),
        **errors,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
