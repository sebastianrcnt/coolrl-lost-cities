"""Recover action logs and check against saved match totals."""

import sys
from pathlib import Path

import jax
import numpy as np

from scripts.pure_arena import DEALS, checkpoint, op, play


def main(root, seed):
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, DEALS)
    for rival in ("v4", "v5"):
        for lam in (60, 70):
            net, _ = checkpoint(root / f"d{lam}", lam, 1000, seed)
            valid, total, margin, moves, t = jax.device_get(
                play(net, initial, seats, jax.random.PRNGKey(2026122702), rival, record=True)
            )
            base = root / "arena" / f"{rival}-1000-{lam}"
            with np.load(base.with_suffix(".npz")) as ref:
                matched = (ref["totals"] == total).all(1) & (ref["margin"] == margin)
            if not valid:
                raise ValueError("Invalid replay")
            print(base, matched.sum(), t, flush=True)
            np.savez_compressed(
                str(base) + "-moves.npz",
                moves=moves[:t],
                seats=seats,
                decks=initial.deck_orders,
                matched=matched,
                margin=margin,
                first=initial.round.to_move,
                coins=initial.coin_flips,
                total=total,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
