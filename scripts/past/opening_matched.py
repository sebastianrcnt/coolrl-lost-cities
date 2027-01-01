"""Compare two opening interventions calibrated for similar mean expedition counts."""

import argparse
import json

import jax
import numpy as np
from opening_arena import ARCHIVE, ROOT, checkpoint, load, record

from lost_cities_jax import opponents as op


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20270401)
    args = parser.parse_args()
    out = ROOT / "matched"
    out.mkdir(parents=True, exist_ok=True)
    for name, step, baseline, calibration in [
        ("long", 3000, "regular", "20270327_8192"),
        ("long2", 1500, "regular2", "20270329_8192_step1500"),
    ]:
        net, cap = load(checkpoint(name, step))
        assert cap == 5
        seed = args.seed + (2 if name == "long2" else 0)
        bank = op.paired_bank(seed, args.deals)
        key = jax.random.PRNGKey(seed + 1)
        for rival in (name, baseline, "expert4"):
            other = (
                None
                if rival == "expert4"
                else (net if rival == name else load(checkpoint(rival, 3000))[0])
            )
            source = ROOT / "bias" / f"{name}_{rival}_{calibration}.json"
            if not source.exists():
                source = ARCHIVE / "openstudy/bias" / source.name
            data = json.loads(source.read_text())
            levels = [-8, -6, -4, -2, 0]
            means = [data[f"4_{x}" if x else "natural"]["opened"] for x in levels]
            target = data["5_-32"]["opened"]
            if not (np.all(np.diff(means) > 0) and means[0] <= target <= means[-1]):
                raise ValueError("Calibration does not bracket the target")
            offset = round(float(np.interp(target, means, levels)), 2)
            # Determine the offsets from opening counts alone. Never tune on test games.
            strict, x = record(net, other, bank, key, bias=np.array([0, 0, 0, 0, -32], np.float32))
            flexible, y = record(
                net, other, bank, key, bias=np.array([0, 0, 0, offset, offset], np.float32)
            )
            diff = op.paired_estimate((y > 0).astype(int) - (x > 0))
            row = dict(
                arm=name,
                step=step,
                opponent=rival,
                calibration=str(source),
                offset=offset,
                seed=seed,
                deals=args.deals,
                strict=strict,
                flexible=flexible,
                win_change=diff,
                lead_change=op.paired_estimate(y - x),
            )
            path = out / f"{name}_{rival}_{seed}.json"
            path.write_text(json.dumps(row, indent=2))
            np.savez_compressed(path.with_suffix(".npz"), strict=x, flexible=y)
            print(
                name,
                rival,
                offset,
                np.round(
                    [
                        strict["opened"],
                        flexible["opened"],
                        strict["five"],
                        flexible["five"],
                        strict["win"][0],
                        flexible["win"][0],
                        *diff,
                    ],
                    4,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
