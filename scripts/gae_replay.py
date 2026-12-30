"""Record the GAE sweep's 128 V5 games and a matching Pure control."""

import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.native import load_native
from scripts.gae_investment import GAMES, LAMBDAS, SEEDS
from scripts.pure_arena import checkpoint, op, play


def standard(root, seed, update):
    folder = Path((root / f"verified-{seed}").read_text().strip())
    i = LAMBDAS.index(60)
    fields = dict(x.split("=") for x in (folder / "config.log").read_text().splitlines()[i].split())
    suffix = "" if update == 3000 else f".update{update}"
    path = folder / f"state.bin{suffix}.{i}"
    header = path.read_bytes()[:36]
    net, step = load_native(path)
    if (
        header[:8] != b"LCPPO002"
        or int.from_bytes(header[32:36], "little") != seed
        or int(fields["seed"]) != seed
        or int(fields["model"]) != i
        or abs(float(fields["gae_lambda"]) - 0.6) > 1e-6
        or step != 128 * update
    ):
        raise ValueError(path)
    return net


def main(root, mode):
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, GAMES["v5"] // 2)
    if mode not in ("pure", "standard"):
        raise ValueError(mode)
    for step in [1000] if mode == "pure" else [3000, 1000]:
        for seed in range(5) if mode == "pure" else SEEDS:
            if mode == "pure":
                folder = Path("runs/tmp/pure5") / f"s{seed}" if seed else Path("runs/tmp/pured")
                net, _ = checkpoint(folder / "d60", 60, step, seed)
            else:
                net = standard(root, seed, step)
            valid, total, margin, moves, t = jax.device_get(
                play(net, initial, seats, jax.random.PRNGKey(2026122702), "v5", record=True)
            )
            if not valid:
                raise ValueError("Invalid replay")
            if mode == "standard":
                with np.load(root / f"{seed}-{step}-60-v5.npz") as ref:
                    a, b = ref["a"], ref["b"]
                np.testing.assert_array_equal(total[:, [1, 2, 3, 10, 0]], a[:, [0, 1, 2, 7, 8]])
                np.testing.assert_array_equal(margin, a[:, 7] - b[:, 7])
            dest = root / "arena" / f"{mode}-{step}-{seed}.npz"
            np.savez_compressed(
                dest,
                moves=moves[:t],
                seats=seats,
                decks=initial.deck_orders,
                margin=margin,
                coins=initial.coin_flips,
                total=total,
            )
            print(dest, len(margin), (margin > 0).sum(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
