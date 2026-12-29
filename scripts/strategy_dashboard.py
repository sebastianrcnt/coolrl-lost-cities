"""Check the published CSVs and render the offline comparison."""

import csv
import json
import sys
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def index(rows, updates="update"):
    data = {(r["lambda"], int(r[updates])): r for r in rows}
    if len(data) != 24 or len(rows) != 24:
        raise ValueError("Expected 24 distinct snapshots")
    return data


def collect(folder, matches):
    checks = index(read(folder / "checkpoints.csv"), "updates")
    models = index(read(folder / "manifest.csv"))
    exercises = index(read(folder / "ending.csv"))
    positions = json.loads((folder / "positions.json").read_text())
    end = index(
        [r for r in read(folder / "exact.csv") if r["model"] == "D" and r["test"] == "final_end"]
    )
    arena = read(matches)
    if len(arena) != 48:
        raise ValueError("Expected 48 evaluations")
    opponents = {v: index([r for r in arena if r["opponent"] == v]) for v in ("v4", "v5")}
    result = {}
    for lam in ("0.50", "0.60", "0.70", "0.80", "0.90", "0.97"):
        result[lam] = []
        for step in (250, 500, 750, 1000):
            key = (lam, step)
            ck, model, score = checks[key], models[key], end[key]
            if not (
                ck["sha256"] == ck["repeat_sha256"] == model["checkpoint_sha256"]
                and model["positions_sha256"] == positions["sha256"]
                and int(model["rows"]) == positions["rows"]
                and int(score["positions"]) == 1024
            ):
                raise ValueError(f"Inconsistent snapshot {key}")
            row = {
                name: float(score[name])
                for name in ("scored_mass", "conditional_mistake", "conditional_points")
            }
            row.update({name: float(exercises[key][name]) for name in ("mistake", "missed_win")})
            for opponent, table in opponents.items():
                game = table[key]
                if (
                    game["sha"] != ck["sha256"]
                    or int(game["games"]) != 1024
                    or sum(int(game[x]) for x in ("wins", "losses", "draws")) != 1024
                ):
                    raise ValueError(f"Inconsistent match {key} {opponent}")
                row[opponent] = {
                    name: float(game[name]) if game[name] else None
                    for name in (
                        "win",
                        "margin",
                        "opens",
                        "all_five",
                        "negative_share",
                        "bonus_round",
                        "wager_cards",
                    )
                }
            result[lam].append(row)
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = json.dumps(collect(root, Path(sys.argv[2])), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text()
    (root / "compare.html").write_text(template.replace("/* DATA */null", data))
