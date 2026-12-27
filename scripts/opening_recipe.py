"""Generate a named training config for the public-observation opening comparison."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from lost_cities_jax.ppo import load_config

# Trial names are shared with opening_arena.py, opening_fork.py and opening_self.py.
ARMS = {
    "regular": ("none", None, 20260715),
    "max3": ("none", 3, 20260715),
    "max4": ("none", 4, 20260715),
    "flag": ("opened", None, 20260715),
    "cards": ("context", None, 20260715),
    "cards_max3": ("context", 3, 20260715),
    "cards_max4": ("context", 4, 20260715),
    "regular2": ("none", None, 20260716),
    "cards2": ("context", None, 20260716),
    # Resume these from cards/update3000 and cards2/update3000, respectively.
    "long": ("context", None, 20260815),
    "long2": ("context", None, 20260816),
}


def config(arm):
    head, cap, seed = ARMS[arm]
    cfg = load_config("configs/borealis.yaml")
    cfg.network.card_head = head
    cfg.ppo.opening_limit = cap
    cfg.run.seed = seed
    cfg.run.experiment_name = arm
    cfg.run.total_updates = 1500 if arm == "long2" else 3000
    cfg.run.checkpoint_every = 0
    cfg.run.artifact_root = f"runs/openstudy/{arm}"
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS)
    for arm in parser.parse_args().arms:
        cfg = config(arm)
        path = Path(cfg.run.artifact_root) / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if json.loads(path.read_text()) != asdict(cfg):
                raise ValueError(f"Different config already exists at {path}")
        else:
            path.write_text(json.dumps(asdict(cfg), indent=2))
        print(path)


if __name__ == "__main__":
    main()
