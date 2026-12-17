"""Export the main PPO series plus a local collection of research checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from export_onnx import export_model

from lost_cities_jax.match import match_legal_action_mask, match_reset, match_step
from lost_cities_jax.match_obs import match_observation

PUBLIC = Path("web/public/models")
LOCAL = Path("web/src/model/local")


def collection(root):
    panel = json.loads((root / "robust/panel/results.json").read_text())
    for step, path in panel["paths"].items():
        if step != "2000":
            yield f"ppo{step}", Path(path), True
    (run,) = (root / "ppo3000").glob("*_continuation")
    for path in sorted(run.glob("update[0-9]*")):
        yield f"ppo{2000 + int(path.name[6:])}", path, True
    for path in sorted((root / "response-v3/train").glob("update[0-9]*")):
        step = int(path.name[6:])
        yield f"ppo3000-expert3-{step}", path, step == 1000
    for run in sorted((root / "behavior").glob("**/config.json")):
        cfg = json.loads(run.read_text())
        seed = cfg["run"]["seed"]
        entropy = round(cfg["ppo"]["entropy_coef"] * 100)
        group = "replay" if run.parent.name.endswith("_behavior") else f"seed{seed}-e{entropy}"
        for path in [*sorted(run.parent.glob("update[0-9]*")), run.parent / "latest"]:
            step = cfg["run"]["total_updates"] if path.name == "latest" else int(path.name[6:])
            yield f"{group}-{step}", path, False
    for path in sorted((root / "robust/attackers").glob("vs*/turns*")):
        yield f"{path.parent.name}-{path.name[5:]}", path, False


def validation_positions():
    """Reach legal opening, middle and late game states with varied play."""

    def step(env, key):
        mask = match_legal_action_mask(env)
        obs = match_observation(env, env.round.to_move)
        action = jax.random.categorical(key, jax.numpy.where(mask, 0.0, -jax.numpy.inf))
        return match_step(env, action)[0], (obs, mask)

    def one(key):
        init, play = jax.random.split(key)
        _, (obs, mask) = jax.lax.scan(step, match_reset(init), jax.random.split(play, 120))
        return obs[::15], mask[::15]

    obs, mask = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(1450), 16))
    return tuple(np.asarray(x).reshape(-1, x.shape[-1]) for x in (obs, mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    positions = validation_positions()
    failed = []
    seen = set()
    for name, path, main_model in collection(Path("runs")):
        if args.main_only and not main_model:
            continue
        if name in seen:
            raise ValueError(f"Duplicate id: {name}")
        seen.add(name)
        output = (PUBLIC if main_model else LOCAL) / f"{name}.onnx"
        manifest = output.with_suffix(".json")
        if manifest.exists() and output.exists():
            info = json.loads(manifest.read_text())
            if (
                info["source_checkpoint"] == str(path)
                and info["model_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
                and info.get("validation_positions") == len(positions[0])
                and output.stat().st_mtime >= path.stat().st_mtime
            ):
                continue
        config = path.parent / "config.json"
        if not config.exists():
            config = Path("configs/borealis.yaml")
        try:
            export_model(path, config, output, name, positions=positions)
        except AssertionError as exc:
            print(name, "failed validation", str(exc)[:250], flush=True)
            failed.append(name)
    if failed:
        raise SystemExit(f"Validation failed for {failed}")
    print(f"Verified {len(seen)} models")


if __name__ == "__main__":
    main()
