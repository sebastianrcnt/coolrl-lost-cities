"""Lost Cities strategy benchmark. Keep public inputs separate from grading data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.strategy_advanced import AdvancedSuite
from scripts.strategy_exact import _play_gain, evaluate

VERSION = "lc-strategy-v1"
# V4 trajectory seed, number of matches, puzzle seed, variants per ordered color pair.
SPLITS = {"dev": (73101, 64, 73102, 2), "test": (73201, 256, 73202, 8)}


def digest(arrays):
    h = hashlib.sha256()
    for key, x in sorted(arrays.items()):
        h.update(str((key, x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def save(path, data):
    np.savez_compressed(path, **data)
    return digest(data)


def read(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if digest(data) != expected:
        raise ValueError(f"Bank mismatch in {path}")
    return data


def matched_views(natural, seed, matches):
    from lost_cities_jax.match_eval import match_bank
    from scripts.strategy_interventions import denial_pairs, reconstruct, tempo_pairs

    orders = tuple(map(np.asarray, match_bank(seed, matches)))
    extra, groups = [], {}
    for target in (10, 30):
        row, ahead, behind, a, b = tempo_pairs(natural, target).T
        views = reconstruct(
            natural, orders, np.tile(row, 2), donors=np.r_[a, b], carry=np.r_[ahead, behind]
        )
        np.testing.assert_array_equal(
            views["carry"] + views["margin"], np.repeat([target, -target], len(row))
        )
        extra.append(views)
        groups[f"tempo{target}"] = natural["game"][row]
    pairs = denial_pairs(natural)
    row, slot, old, control = pairs.T
    card = natural["hand"][row, slot]
    subset = np.flatnonzero(control)
    swaps = np.r_[old, old, old[subset]], np.r_[card - 1, card + 1, card[subset] + 3]
    extra.append(reconstruct(natural, orders, np.r_[row, row, row[subset]], swaps=swaps))
    groups["denial"] = pairs
    return extra, groups


def matched_metrics(p, cases, games):
    from scripts.strategy_interventions import denial_response, tempo_response

    report = {}
    for key in ("tempo10", "tempo30"):
        group = cases[key]
        size = 2 * len(group)
        report[key] = dict(
            pairs=len(group), games=len(np.unique(group)), **tempo_response(p[:size], group)
        )
        p = p[size:]
    report["denial"] = list(denial_response(p, cases["denial"], games))
    return report


def build(folder, split):
    from scripts.strategy_data import collect
    from scripts.strategy_fixtures import bank

    seed, matches, puzzles, variants = SPLITS[split]
    natural = collect(matches, seed, include_obs=True)
    cases = bank(puzzles, variants, bonus_controls=True)
    # Query the same puzzles twice, with unrestricted and stock-only draw menus.
    # No game IDs, future views in trajectory order, V4 actions or targets in input.
    extra, groups = matched_views(natural, seed, matches)
    inputs = {
        k: np.concatenate([v[k] for v in (natural, cases, cases, *extra)])
        for k in ("obs", "carry", "mask")
    }
    n, m = len(natural["game"]), len(cases["game"])
    inputs["mask"][n + m : n + 2 * m] &= np.arange(96) % 6 == 0
    size = len(inputs["mask"])
    if inputs["obs"].shape != (size, 501) or not inputs["mask"].any(1).all():
        raise ValueError("Unexpected observation or empty action mask")
    order = np.random.default_rng(puzzles + 1).permutation(size)
    folder.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        version=VERSION, split=split, matches=matches, natural=n, puzzles=m, queries=size
    )
    manifest["inputs"] = save(folder / "inputs.npz", {k: v[order] for k, v in inputs.items()})
    del natural["obs"], cases["obs"]
    manifest["natural_key"] = save(folder / "natural.npz", natural)
    manifest["case_key"] = save(
        folder / "cases.npz", dict(**cases, **groups, inverse=np.argsort(order))
    )
    check_manifest(manifest, split)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


def load_run(folder):
    """Actor of an update folder of a JAX run and a hash of its weights."""
    import hashlib

    import jax

    from lost_cities_jax.match_ppo import create_match_train_state
    from lost_cities_jax.opponents import actor_weights
    from lost_cities_jax.ppo import load_config, restore_checkpoint

    cfg = load_config(folder.parent / "config.json")
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    actor = actor_weights(restore_checkpoint(folder, state).params, cfg.network)
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(actor):
        digest.update(np.asarray(leaf, np.float32).tobytes())
    return actor, digest.hexdigest()


def infer(inputs, checkpoint):
    mask = inputs["mask"]
    if checkpoint is None:
        return mask / mask.sum(1, keepdims=True), "uniform"
    import jax

    from lost_cities_jax.bidi import MinimalActor
    from lost_cities_jax.native import load_native
    from scripts.sets_strategy import probabilities
    from scripts.strategy_data import predict_all, sha256

    jax.config.update("jax_default_matmul_precision", "highest")
    if checkpoint.is_dir():
        actor, identity = load_run(checkpoint)
    else:
        actor, identity = load_native(checkpoint)[0], sha256(checkpoint)
    if isinstance(actor, MinimalActor):
        x = inputs["obs"]
        positions = dict(
            mask=mask,
            loc=x[:, :420].reshape(-1, 60, 7).argmax(2),
            deck_remaining=np.rint(x[:, 420] * 44),
            step=np.rint(x[:, 422] * 400),
            carry=inputs["carry"],
            round=x[:, 464:467].argmax(1),
        )
        prob = predict_all(actor, positions)
    else:
        prob = probabilities(actor, inputs)
    return prob, identity


def validate(p, mask):
    if (
        p.shape != mask.shape
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or np.any(p[~mask])
        or not np.allclose(p.sum(1, dtype=float), 1, rtol=0, atol=2e-6)
    ):
        raise ValueError("Expected normalized legal probabilities in input row order")


def run(folder, args):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.model):
        raise ValueError("Invalid model ID")
    manifest = json.loads((folder / "manifest.json").read_text())
    check_manifest(manifest, args.split)
    inputs = read(folder / "inputs.npz", manifest["inputs"])
    path = folder / f"pred-{args.model}.npz"
    if args.command == "infer":
        if bool(args.checkpoint) == (args.model == "uniform"):
            raise ValueError("Use --model uniform alone or a named model with --checkpoint")
        p, identity = infer(inputs, args.checkpoint)
        validate(p, inputs["mask"])
        np.savez_compressed(path, prob=p, inputs=manifest["inputs"], identity=identity)
        print(path, identity)
        return
    with np.load(path, allow_pickle=False) as pred:
        if pred["inputs"].item() != manifest["inputs"]:
            raise ValueError("Wrong prediction bank")
        p, identity = pred["prob"], str(pred["identity"].item())
    validate(p, inputs["mask"])
    natural = read(folder / "natural.npz", manifest["natural_key"])
    cases = read(folder / "cases.npz", manifest["case_key"])
    inverse = cases.pop("inverse")
    report = grade(natural, cases, p[inverse])
    report.update(
        model=args.model, identity=identity, predictions=digest({"prob": p}), bank=manifest
    )
    output = folder / f"report-{args.model}.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


def stock_gap(cases):
    """All optimal stock-ending actions tie. Other draws are outside this exercise."""
    color, k = np.divmod(cases["hand"], 12)
    length = np.take_along_axis(cases["length"], color, 1)
    wagers = np.take_along_axis(cases["wagers"], color, 1)
    gain = _play_gain(length, wagers, np.where(k < 3, 0, k - 1))
    delta = np.full(cases["mask"].shape, -1000)
    delta[:, ::12] = gain
    delta[:, 6::12] = 0
    delta[~cases["mask"]] = -1000
    return delta.max(1, keepdims=True) - delta


def interval(values):
    """Wilson 95% interval over generated pairs, not training seeds."""
    n = len(values)
    z = 1.95996398454
    p = float(values.mean())
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [max(0, center - radius), min(1, center + radius)]


def puzzles(cases, free, forced):
    gap = stock_gap(cases)
    labels = cases["template"]
    best = gap == 0
    rows = np.arange(len(labels))
    greedy = forced.argmax(1)
    loss = gap[rows, greedy]
    mass = (forced * best).sum(1)
    ends = free[:, ::6].sum(1)
    result = {}
    for name in sorted({label.removesuffix("_on").removesuffix("_off") for label in labels}):
        single = labels == name
        reversal = {}
        if single.any():
            idx = single
            hit = loss[idx] == 0
            sampled = mass[idx]
        else:
            off, on = labels == name + "_off", labels == name + "_on"
            if off.sum() != on.sum() or (best[off] & best[on]).any():
                raise ValueError(f"Not a strict decision reversal: {name}")
            idx = off | on
            hit = (loss[off] == 0) & (loss[on] == 0)
            sampled = mass[off] * mass[on]
            reversal = dict(
                off_hits=int((loss[off] == 0).sum()),
                on_hits=int((loss[on] == 0).sum()),
                unchanged=int((greedy[off] == greedy[on]).sum()),
                reversed_wrong_way=int(
                    (best[rows[off], greedy[on]] & best[rows[on], greedy[off]]).sum()
                ),
            )
        result[name] = dict(
            units=len(hit),
            top1_hits=int(hit.sum()),
            top1_rate=float(hit.mean()),
            top1_wilson95=interval(hit),
            sampled_rate=float(sampled.mean()),
            top1_lost_per_view=float(loss[idx].mean()),
            sampled_lost_per_view=float((forced[idx] * gap[idx]).sum(1).mean()),
            free_end_mass=float(ends[idx].mean()),
            **reversal,
        )
    return result


def behavior(data, prob):
    report = {r["metric"]: r for r in AdvancedSuite(data).evaluate(prob)}
    # First turn of each player, one opportunity per candidate color.
    color, k = np.divmod(data["hand"], 12)
    play = prob.reshape(-1, 8, 2, 6)[:, :, 0].sum(2)
    same = color[:, :, None] == np.arange(5)
    total = (np.where(k < 3, 0, k - 1)[:, :, None] * same).sum(1)
    bets = ((k < 3)[:, :, None] * same).sum(1)
    for strength, lo, hi in (("weak", 1, 10), ("middle", 11, 19), ("strong", 20, 55)):
        for w in (0, 1):
            eligible = (
                (data["step"][:, None] <= 1)
                & (data["length"] == 0)
                & (total >= lo)
                & (total <= hi)
                & (bets == w)
            )
            mass = (play[:, :, None] * same).sum(1)[eligible]
            report[f"open_{strength}_w{w}"] = dict(
                opportunities=len(mass),
                n_games=len(np.unique(data["game"][eligible.any(1)])),
                value=float(mass.mean()) if len(mass) else None,
            )
    return report


def grade(natural, cases, prob):
    n, m = len(natural["game"]), len(cases["game"])
    p, free, forced, matched = np.split(prob, [n, n + m, n + 2 * m])
    return dict(
        exact={r["test"]: r for r in evaluate(natural, p)},
        exercises=puzzles(cases, free, forced),
        diagnostics=behavior(natural, p),
        matched=matched_metrics(matched, cases, natural["game"]),
    )


def check_manifest(manifest, split):
    path = Path(__file__).resolve().parents[1] / "configs" / "strategy-v1" / f"{split}.json"
    if manifest != json.loads(path.read_text()):
        raise ValueError(f"Unexpected {VERSION} {split} bank")


def compare(folder, split):
    reports = [json.loads(f.read_text()) for f in sorted(folder.glob("report-*.json"))]
    if not reports:
        raise ValueError("No scored policies")
    for report in reports:
        check_manifest(report["bank"], split)
    lines = [
        f"# {VERSION} · {split}",
        "",
        "| 지표 | 표본 | " + " | ".join(d["model"] for d in reports) + " |",
        "|---|---|" + "---:|" * len(reports),
    ]

    def row(label, count, fn, fmt=".1%"):
        values = [fn(d) for d in reports]
        cells = ["—" if v is None else format(v, fmt) for v in values]
        lines.append(f"| {label} | {count} | " + " | ".join(cells) + " |")

    r = reports[0]
    for name, field, fmt in (
        ("종료 확률", "scored_mass", ".1%"),
        ("종료 시 실수율", "conditional_mistake", ".2%"),
        ("종료 시 손실 점수", "conditional_points", ".3f"),
    ):
        row(
            name,
            r["exact"]["final_end"]["positions"],
            lambda d: d["exact"]["final_end"][field],
            fmt,
        )
    for name, label in (
        ("rank", "같은 색 최대 득점"),
        ("repeat_wager", "재투자 손실 회피"),
        ("open", "개설 비용"),
        ("multiplier", "투자 배수"),
        ("bonus", "8장 보너스 대 10점"),
        ("bonus20", "8장 보너스 대 20점"),
        ("bonus27", "8장 보너스 대 27점"),
    ):
        units = r["exercises"][name]["units"]
        count = str(units) + ("쌍" if name not in ("rank", "repeat_wager") else "개")
        row(
            label + " · Top1",
            count,
            lambda d: None if d["identity"] == "uniform" else d["exercises"][name]["top1_hits"],
            "d",
        )
        row(label + " · 확률 선택", count, lambda d: d["exercises"][name]["sampled_rate"])
    for name, label in (
        ("order_low", "작은 수 등록"),
        ("order_skip", "큰 수 먼저 등록"),
        ("shed_dead", "못 쓰는 카드 버리기"),
        ("shed_live", "쓸 수 있는 카드 버리기"),
        ("retrieve_live", "쓸 수 있는 더미 회수"),
        ("retrieve_dead", "못 쓰는 더미 회수"),
        ("open_weak_w1", "투자 1장과 숫자 합 1~10 개설"),
        ("open_strong_w1", "투자 1장과 숫자 합 20 이상 개설"),
    ):
        measure = r["diagnostics"][name]
        row(
            label,
            measure.get("n_states", measure.get("opportunities")),
            lambda d: d["diagnostics"][name]["value"],
        )
    for key in ("tempo10", "tempo30"):
        row(
            f"±{key[5:]}점 덱 인출 변화(%p)",
            r["matched"][key]["pairs"],
            lambda d: 100 * d["matched"][key]["delta"],
            "+.2f",
        )
    row(
        "상대가 못 쓰게 될 때 버림 변화(%p)",
        r["matched"]["denial"][0]["n_states"],
        lambda d: 100 * d["matched"]["denial"][0]["delta"],
        "+.2f",
    )
    lines += [
        "",
        "Top1은 정답 개수이며 쌍 문제는 양쪽 모두 맞혀야 한다. 균등 정책은 동률이라 Top1을 생략한다.",
        "종료 시 손실은 덱을 뽑아 끝내는 선택끼리 비교한다. 행동 성향은 정답률이 아니다.",
        "등록·버림·회수는 공통으로 가능한 후속 선택에 배정한 확률을 후보 쌍과 국면 순으로 평균한다.",
        "템포는 앞설 때 덱 인출 확률에서 뒤질 때의 확률을 뺀 값이다.",
    ]
    path = folder / "comparison.md"
    path.write_text("\n".join(lines) + "\n")
    print(path)


def verify(folder):
    """Check every forced placement against the card-list scorer and audit isolation."""
    from scripts.pure_review import gain

    seen = set()
    for split in SPLITS:
        root = folder / split
        manifest = json.loads((root / "manifest.json").read_text())
        check_manifest(manifest, split)
        inputs = read(root / "inputs.npz", manifest["inputs"])
        if set(inputs) != {"obs", "mask", "carry"}:
            raise ValueError("Unexpected public field")
        current = set(map(bytes, inputs["obs"]))
        if seen & current:
            raise ValueError("Shared observation across splits")
        seen.update(current)
        cases = read(root / "cases.npz", manifest["case_key"])
        natural = read(root / "natural.npz", manifest["natural_key"])
        n, m = manifest["natural"], manifest["puzzles"]
        masks = inputs["mask"][cases["inverse"]]
        np.testing.assert_array_equal(masks[:n], natural["mask"])
        np.testing.assert_array_equal(masks[n : n + m], cases["mask"])
        np.testing.assert_array_equal(
            masks[n + m : n + 2 * m], cases["mask"] & (np.arange(96) % 6 == 0)
        )
        gaps = stock_gap(cases)
        for i, hand in enumerate(cases["hand"]):
            cols = [[] for _ in range(5)]
            for card in np.flatnonzero(cases["loc"][i] == 1):
                cols[card // 12].append(int(card))
            gains = [gain(cols[c // 12], int(c)) for c in hand]
            best = max([0] + [g for g in gains if g is not None])
            for slot, g in enumerate(gains):
                a = 12 * slot
                if (
                    cases["mask"][i, a] != (g is not None)
                    or gaps[i, a + 6] != best
                    or (g is not None and gaps[i, a] != best - g)
                ):
                    raise ValueError(f"Wrong stock regret at {split}/{i}/{slot}")
        print(split, m, "puzzles verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/lc-v1"))
    parser.add_argument("command", choices=("build", "infer", "score", "compare", "verify"))
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--model", default="uniform")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    folder = args.root / args.split
    if args.command == "verify":
        verify(args.root)
        return
    if args.command == "compare":
        compare(folder, args.split)
        return
    if args.command == "build":
        build(folder, args.split)
        return
    run(folder, args)


if __name__ == "__main__":
    main()
