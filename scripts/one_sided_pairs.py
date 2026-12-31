"""Compare one-sided behavioural tests with matched decision reversals.

Plan, fixed before scoring: docs/plans/one-sided-pairs.md. Build and infer run in
the CPU container (scripts/one_sided_pairs.sh). Score only needs NumPy and SciPy.
The lc-strategy-v1 bank is read, never written. Rows are v1 then confirm, each
with unrestricted draws and then with deck draws only, then the stay pairs with deck
draws only. Stay pairs were added after the first scoring; see the plan's change log.
"""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.strategy_bench import check_manifest, digest, infer, read, save, stock_gap, validate

REPO = Path(__file__).resolve().parents[1]
CONFIRM = "one-sided-confirm-v1"
CONFIRM_SEED, VARIANTS = 73402, 8
STAY = "one-sided-stay-v1"
STAY_SEED = 73403
BANKS = ("v1", "confirm")
# The side where the named rule decides the best move. Chosen from the rules.
CONCEPT = dict(open="off", multiplier="on", bonus="on", bonus20="on", bonus27="on")
FAMILY = dict(open="open", multiplier="multiplier", bonus="bonus", bonus20="bonus", bonus27="bonus")
UPDATES = (250, 500, 750, 1000)
LAMBDAS = (50, 60, 70, 80, 90, 97)
ARCHS = ("concat", "pure", "standard", "card", "mean", "others")
THETA, PHI, MARGIN, RISE = 0.8, 0.5, 0.05, 0.10
THETAS, PHIS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95), (0.25, 0.5, 0.8)
MARGINS, RISES, FLAT = (0.02, 0.05, 0.10), (0.05, 0.10, 0.20), 0.05
BINS = ((0, 0.1), (0.1, 0.5), (0.5, 1.01))
STOCK = np.arange(96) % 6 == 0


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


# Scoring one policy ------------------------------------------------------------


def sides(cases, name):
    """Rows of matched off and on views, in generation order."""
    labels = cases["template"]
    off, on = (np.flatnonzero(labels == f"{name}_{side}") for side in ("off", "on"))
    if len(off) != len(on) or not len(off):
        raise ValueError(f"Unpaired exercise {name}")
    for key in ("hand", "mask"):
        np.testing.assert_array_equal(cases[key][off], cases[key][on])
    return off, on


def pair_table(cases, free, forced, name):
    """One value per matched pair. Best sets are disjoint, so outcomes are exclusive."""
    gap = stock_gap(cases)
    best = gap == 0
    margin = runner_up(gap, cases["mask"])
    off, on = sides(cases, name)
    if (best[off] & best[on]).any():
        raise ValueError(f"Not a strict decision reversal: {name}")
    rows = np.arange(len(off))
    a, b = forced[off].argmax(1), forced[on].argmax(1)
    fa, fb = free[off].argmax(1), free[on].argmax(1)
    p_off, p_on = forced[off].astype(float), forced[on].astype(float)
    menu = cases["mask"] & STOCK
    chance = {k: (best & menu)[i].sum(1) / menu[i].sum(1) for k, i in (("off", off), ("on", on))}
    ends = np.minimum(free[off][:, STOCK].sum(1), free[on][:, STOCK].sum(1))
    return dict(
        off=best[off][rows, a],
        on=best[on][rows, b],
        same_action=a == b,
        stick_off=best[off][rows, a] & best[off][rows, b],
        stick_on=best[on][rows, a] & best[on][rows, b],
        reversed=best[on][rows, a] & best[off][rows, b],
        mass_off=(p_off * best[off]).sum(1),
        mass_on=(p_on * best[on]).sum(1),
        shift=((p_on - p_off) * best[on]).sum(1),
        free_off=best[off][rows, fa],
        free_on=best[on][rows, fb],
        end=ends,
        chance_off=chance["off"],
        chance_on=chance["on"],
        chance_pair=chance["off"] * chance["on"],
        gap_off=margin[off],
        gap_on=margin[on],
        lost_off=gap[off][rows, a],
        lost_on=gap[on][rows, b],
        sampled_lost_off=(p_off * gap[off]).sum(1),
        sampled_lost_on=(p_on * gap[on]).sum(1),
    )


def runner_up(gap, mask):
    """Points between the best and the best non-optimal stock-ending action."""
    return np.where(mask & STOCK & (gap > 0), gap, 10**6).min(1)


def stay_table(cases, forced, name):
    """Matched views whose unique best action survives the same earlier change."""
    gap = stock_gap(cases)
    off, on = sides(cases, name)
    best = (gap == 0) & cases["mask"] & STOCK
    if (best[off] != best[on]).any() or (best[off].sum(1) != 1).any():
        raise ValueError(f"The best action moved in {name}")
    if (cases["obs"][off] == cases["obs"][on]).all(1).any():
        raise ValueError(f"The change is invisible in {name}")
    rows = np.arange(len(off))
    a, b = forced[off].argmax(1), forced[on].argmax(1)
    p_off, p_on = forced[off].astype(float), forced[on].astype(float)
    hit_off, hit_on = best[off][rows, a], best[on][rows, b]
    margin = runner_up(gap, cases["mask"])
    return dict(
        stay_off=hit_off,
        stay_on=hit_on,
        stay_pair=hit_off & hit_on,
        stay_changed=a != b,
        stay_broken=hit_off != hit_on,
        stay_sampled_pair=(p_off * best[off]).sum(1) * (p_on * best[on]).sum(1),
        stay_moved_mass=np.abs(p_on - p_off).sum(1) / 2,
        stay_gap=(margin[off] + margin[on]) / 2,
        stay_lost=(gap[off][rows, a] + gap[on][rows, b]) / 2,
    )


def spread(values):
    """Standard error over 20 ordered color pairs. Not a training-seed interval."""
    means = np.asarray(values, dtype=float).reshape(20, -1).mean(1)
    return float(means.std(ddof=1) / 20**0.5)


def summarize(name, t, picked=slice(None)):
    on, off = t["on"][picked], t["off"][picked]
    n = len(on)
    if not n:
        return None
    mean = {k: float(np.mean(v[picked])) for k, v in t.items()}
    side = CONCEPT[name]
    other = "on" if side == "off" else "off"
    m_on, m_off = t["mass_on"][picked], t["mass_off"][picked]
    return dict(
        pairs=n,
        both=float((on & off).mean()),
        only_on=float((on & ~off).mean()),
        only_off=float((off & ~on).mean()),
        neither=float((~on & ~off).mean()),
        on=mean["on"],
        off=mean["off"],
        concept_side=side,
        concept=mean[side],
        flipped=mean[other],
        average=(mean["on"] + mean["off"]) / 2,
        minimum=min(mean["on"], mean["off"]),
        pair=float((on & off).mean()),
        independent=mean["on"] * mean["off"],
        pair_minus_independent=float((on & off).mean()) - mean["on"] * mean["off"],
        pair_floor=max(0.0, mean["on"] + mean["off"] - 1),
        **{k: mean[k] for k in ("chance_on", "chance_off", "chance_pair")},
        same_action=mean["same_action"],
        stick_concept=mean["stick_" + side],
        stick_flipped=mean["stick_" + other],
        reversed=mean["reversed"],
        shift=mean["shift"],
        sampled_on=mean["mass_on"],
        sampled_off=mean["mass_off"],
        sampled_pair=float((m_on * m_off).mean()),
        free_on=mean["free_on"],
        free_off=mean["free_off"],
        free_pair=float((t["free_on"] & t["free_off"])[picked].mean()),
        end_mass=mean["end"],
        **{
            f"{k}_{s}": mean[f"{k}_{s}"]
            for k in ("gap", "lost", "sampled_lost")
            for s in ("on", "off")
        },
    )


def grade(cases, free, forced):
    for name in CONCEPT:
        t = pair_table(cases, free, forced, name)
        row = summarize(name, t)
        for key, values in (
            ("concept", t[CONCEPT[name]]),
            ("pair", t["on"] & t["off"]),
            ("shift", t["shift"]),
        ):
            row[key + "_item_se"] = spread(values)
        bins = []
        for lo, hi in BINS:
            part = summarize(name, t, (t["end"] >= lo) & (t["end"] < hi))
            if part:
                bins.append(dict(end_low=lo, end_high=min(hi, 1), **part))
        yield name, row, bins


def controls(cases):
    """Known policies as (free, forced) probabilities. Hand-only ones cannot reverse."""
    gap = stock_gap(cases)
    hand, mask = cases["hand"], cases["mask"]
    rows = np.arange(len(hand))
    eye = np.eye(96)
    rank = np.where(hand % 12 < 3, 0, hand % 12 - 1)
    highest = 12 * np.where(mask[:, ::12], rank, -1).argmax(1)
    best = gap.argmin(1)
    swapped = best.copy()
    for name in CONCEPT:
        off, on = sides(cases, name)
        swapped[off], swapped[on] = best[on], best[off]
    acts = dict(
        fixed_target=cases["target"],
        fixed_highest=highest,
        fixed_discard=np.full(len(hand), 6),
        oracle=best,
        reversed_oracle=swapped,
    )
    for name, action in acts.items():
        if not mask[rows, action].all():
            raise ValueError(f"Illegal control {name}")
        yield name, eye[action], eye[action]
    forced = mask & STOCK
    yield "uniform", mask / mask.sum(1, keepdims=True), forced / forced.sum(1, keepdims=True)


def switcher(cases):
    """Follows the edited fact alone, never the points. Solves switches, breaks stays."""
    act = cases["target"].copy()
    for name in CONCEPT:
        off, _ = sides(cases, name)
        act[off] = 6 if name == "open" else 12 * cases["other"][off]
    return np.eye(96)[act]


# Banks and checkpoints -----------------------------------------------------------


def build(root):
    from scripts.strategy_fixtures import bank

    cases = bank(CONFIRM_SEED, VARIANTS, bonus_controls=True)
    folder = root / "confirm"
    folder.mkdir(parents=True)
    seen = {}
    for split in ("dev", "test"):
        old = REPO / "runs/tmp/lc-v1" / split
        manifest = json.loads((old / "manifest.json").read_text())
        check_manifest(manifest, split)
        seen[split] = set(map(bytes, read(old / "inputs.npz", manifest["inputs"])["obs"]))
        if seen[split] & set(map(bytes, cases["obs"])):
            raise ValueError(f"Confirmation views overlap v1 {split}")
    manifest = dict(
        version=CONFIRM,
        puzzle_seed=CONFIRM_SEED,
        variants=VARIANTS,
        puzzles=len(cases["game"]),
        cases=save(folder / "cases.npz", cases),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


def stay_recipe(name, a, b, variant):
    """Own earlier plays, two key cards and the target. The first play is the edited one."""
    from_target = variant % 2 == 1
    a *= 12
    b *= 12
    if name == "open":
        x = 5 + variant % 4
        return [a + 3, b + 3], [a + x, b + x + 1 + variant % (11 - x)], a + x
    if name == "multiplier":
        if from_target:
            x = 8 + variant // 2
            return [a, a + 3, b + 3], [a + x, b + 4 + variant // 2], a + x
        x = 4 + variant // 4
        return [a, a + 3, b + 3], [a + x, b + 10 + variant // 2 % 2], a + x
    bets = dict(bonus=[], bonus20=[b], bonus27=[b, b + 1])[name]
    if from_target:  # The bonus appears, but the 9 already beat the other color.
        low = [] if name == "bonus27" else [b + 3]
        other = b + dict(bonus=6 + variant // 2, bonus20=4 + variant // 2 % 2, bonus27=3)[name]
        return [*range(a + 3, a + 10), *bets, *low], [a + 10, other], a + 10
    other = b + (10 if name == "bonus27" else 11)
    return [*range(a + 4, a + 10), *bets, b + 3], [a + 10, other], a + 10


def deal(plays, key, a, b, rng):
    """The v1 construction for given cards: matched decks with one play or discard changed."""
    from itertools import chain

    from scripts.strategy_fixtures import _fifo

    filler = [i for i in range(60) if i // 12 not in (a, b)]
    hand = key + rng.choice(filler, 6, replace=False).tolist()
    cover = next(i for i in range(12 * a, 12 * a + 12) if i not in plays + key)
    free = [i for i in range(60) if i not in plays + hand + [cover]]
    rng.shuffle(free)
    rest = free[:31]
    mine = plays + [cover] + free[31:] + hand
    k = int(rng.integers(8, 18))
    rest[:k] = sorted(rest[:k])
    deck = rest[:8] + mine[:8]
    deck.extend(chain.from_iterable(zip(rest[8:29], mine[8:], strict=True)))
    deck.extend(rest[29:])
    on = [0] * 43
    on[::2] = _fifo(rest, k, 22)
    on[1::2] = _fifo(mine, len(plays), 21)
    off = on.copy()
    off[1] += 6
    return deck, off, on


def stay_bank(seed=STAY_SEED):
    from itertools import permutations

    from scripts.strategy_fixtures import replay

    rng = np.random.default_rng(seed)
    rows = []
    for name in CONCEPT:
        for a, b in permutations(range(5), 2):
            for variant in range(VARIANTS):
                plays, key, target = stay_recipe(name, a, b, variant)
                deck, off, on = deal(plays, key, a, b, rng)
                rows += [(f"{name}_off", deck, off, target), (f"{name}_on", deck, on, target)]
    labels, decks, actions, targets = map(np.asarray, zip(*rows, strict=True))
    data = replay(decks, actions)
    slot = data["hand"] == targets[:, None]
    data |= dict(template=labels, target=12 * slot.argmax(1), other=other_slot(data, targets))
    for name in CONCEPT:
        off, on = sides(data, name)
        for key in ("discard", "target", "other"):
            np.testing.assert_array_equal(data[key][off], data[key][on])
        stay_table(data, np.eye(96)[data["target"]], name)
    return data


def other_slot(data, targets):
    """Slot of the one candidate in the second key color."""
    color = data["hand"] // 12
    length = np.take_along_axis(data["length"], color, 1)
    hit = (length > 0) & (color != targets[:, None] // 12)
    if not (hit.sum(1) == 1).all():
        raise ValueError("Ambiguous alternative")
    return hit.argmax(1)


def build_stay(root):
    folder = root / "stay"
    data = stay_bank()
    old, _ = load_banks(root, REPO / "runs/tmp/lc-v1/test", stay=False)
    if set(map(bytes, data["obs"])) & set(map(bytes, old["confirm"]["obs"])):
        raise ValueError("Stay views repeat confirmation views")
    folder.mkdir(parents=True)
    manifest = dict(
        version=STAY,
        puzzle_seed=STAY_SEED,
        variants=VARIANTS,
        puzzles=len(data["game"]),
        cases=save(folder / "cases.npz", data),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


def load_banks(root, v1, stay=True):
    """Public inputs and grading keys. Both banks are checked against pinned hashes."""
    manifest = json.loads((v1 / "manifest.json").read_text())
    check_manifest(manifest, "test")
    inputs = read(v1 / "inputs.npz", manifest["inputs"])
    cases = read(v1 / "cases.npz", manifest["case_key"])
    n, m = manifest["natural"], manifest["puzzles"]
    rows = cases["inverse"][n : n + 2 * m]
    old = {k: v[rows] for k, v in inputs.items()}
    fresh_manifest = json.loads((root / "confirm/manifest.json").read_text())
    if fresh_manifest != json.loads((REPO / "configs/one-sided-pairs/confirm.json").read_text()):
        raise ValueError("Unexpected confirmation bank")
    fresh = read(root / "confirm/cases.npz", fresh_manifest["cases"])
    new = {k: np.concatenate([fresh[k]] * 2) for k in ("obs", "carry", "mask")}
    new["mask"][len(fresh["mask"]) :] &= STOCK
    keys = {"v1": {k: v for k, v in cases.items() if len(v) == m}, "confirm": fresh}
    parts = [old, new]
    if stay:
        pinned = json.loads((REPO / "configs/one-sided-pairs/stay.json").read_text())
        if json.loads((root / "stay/manifest.json").read_text()) != pinned:
            raise ValueError("Unexpected stay bank")
        held = read(root / "stay/cases.npz", pinned["cases"])
        keys["stay"] = held
        parts.append(dict(obs=held["obs"], carry=held["carry"], mask=held["mask"] & STOCK))
    return keys, {k: np.concatenate([part[k] for part in parts]) for k in new}


def state(folder, update):
    return folder / ("state.bin" if update == 1000 else f"state.bin.update{update}")


def catalog(six):
    """Finished checkpoints in a fixed order. Partial six-way jobs are listed apart."""
    with (REPO / "docs/results/scratchpad/2026-12-30-pure-five-seeds/seeds.csv").open() as f:
        known = {
            (int(r["seed"]), round(100 * float(r["lambda"])), int(r["update"])): r["sha256"]
            for r in csv.DictReader(f)
        }
    jobs, missing = [], []
    for seed in range(5):
        base = REPO / "runs/tmp" / ("pured" if seed == 0 else f"pure5/s{seed}")
        for lam in LAMBDAS:
            for u in UPDATES:
                jobs.append(
                    dict(
                        group="pure",
                        model="pure",
                        seed=seed,
                        lam=lam,
                        update=u,
                        path=state(base / f"d{lam}", u),
                        expected=known[seed, lam, u],
                    )
                )
    for seed in range(1, 6):
        for arch in ARCHS:
            job = six / f"s{seed}-{arch}"
            if not (job / "ready").exists():
                missing.append(f"s{seed}-{arch}")
                continue
            for u in UPDATES:
                path = state(job / "run", u)
                twin = path.with_name(path.name.replace("state", "repeat"))
                jobs.append(
                    dict(
                        group="six",
                        model=arch,
                        seed=seed,
                        lam=60,
                        update=u,
                        path=path,
                        expected=None,
                        repeat_identical=sha256(path) == sha256(twin),
                    )
                )
    for model, update, path in (
        ("f", 3000, "cuda-rYHZnz/state.bin"),
        ("card", 10000, "f-review-ReDX6c/card.bin"),
    ):
        identity = json.loads(
            (
                REPO / f"docs/results/scratchpad/2026-12-30-strategy-bench-v1/report-{model}.json"
            ).read_text()
        )["identity"]
        jobs.append(
            dict(
                group="explored",
                model=model,
                seed=0,
                lam=60,
                update=update,
                path=REPO / "runs/tmp" / path,
                expected=identity,
            )
        )
    for job in jobs:
        job["id"] = "{group}-{model}-s{seed}-d{lam}-{update}".format(**job)
    return jobs, missing


def predict(root, v1, six):
    _, inputs = load_banks(root, v1)
    bank = digest(inputs)
    folder = root / "pred"
    folder.mkdir(exist_ok=True)
    jobs, missing = catalog(six)
    for job in jobs:
        identity = sha256(job["path"])
        if job["expected"] not in (None, identity):
            raise ValueError(f"Checkpoint differs from its report: {job['path']}")
        path = folder / f"{job['id']}.npz"
        if path.exists():
            with np.load(path) as old:
                if (old["identity"].item(), old["bank"].item()) != (identity, bank):
                    raise ValueError(f"Stale prediction {path}")
            continue
        p, loaded = infer(inputs, job["path"])
        if loaded != identity:
            raise ValueError(f"Checkpoint changed while reading {job['path']}")
        validate(p, inputs["mask"])
        partial = path.with_suffix(".partial")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, prob=p, identity=identity, bank=bank)
        partial.rename(path)
        print(job["id"], identity[:12], flush=True)
    print(len(jobs), "checkpoints. Not ready:", " ".join(missing) or "none")


def stay_row(cases, forced, name):
    table = stay_table(cases, forced, name)
    row = {k: float(np.mean(v)) for k, v in table.items()}
    # Even variants keep the other color best, odd ones the target. Opening has one kind.
    if name != "open":
        for label, start in (("other", 0), ("target", 1)):
            row[f"stay_pair_{label}_best"] = float(table["stay_pair"][start::2].mean())
            row[f"stay_changed_{label}_best"] = float(table["stay_changed"][start::2].mean())
    else:
        row |= dict(
            stay_pair_other_best=row["stay_pair"],
            stay_changed_other_best=row["stay_changed"],
            stay_pair_target_best=None,
            stay_changed_target_best=None,
        )
    return row


def versus_switch(pair, stay):
    """Does the policy change more often where the answer really changes?"""
    changed = 1 - pair["same_action"]
    crossed = pair["pair"] + pair["reversed"]
    return dict(
        switch_correct_change=pair["pair"],
        switch_changed=changed,
        switch_crossed=crossed,
        **stay,
        change_excess=changed - stay["stay_changed"],
        correct_change_excess=pair["pair"] - stay["stay_changed"],
    )


# Seed-level summaries --------------------------------------------------------------


def seed_interval(values):
    """Mean, t 95% interval, range over training seeds. None marks an empty seed."""
    from scipy.stats import t

    x = np.array([v for v in values if v is not None], dtype=float)
    n = len(x)
    half = float(t.ppf(0.975, n - 1) * x.std(ddof=1) / n**0.5) if n > 1 else None
    mean = float(x.mean()) if n else None
    return dict(
        seeds=n,
        mean=mean,
        low=None if half is None else mean - half,
        high=None if half is None else mean + half,
        minimum=float(x.min()) if n else None,
        maximum=float(x.max()) if n else None,
    )


def flagged(row, theta=THETA, phi=PHI, side="concept"):
    return row[side] >= theta and row["pair"] < phi


def fixed(row, theta=THETA, phi=PHI, side="concept"):
    return flagged(row, theta, phi, side) and row["stick_" + side] >= 0.5


def other(row):
    return "on" if row["concept_side"] == "off" else "off"


def share(hits, total):
    return hits / total if total else None


def false_passes(cells, theta, phi, side):
    """Question (a) for one set of cells from one seed."""
    passed = [r for r in cells if r[side] >= theta]
    bad = [r for r in passed if r["pair"] < phi]
    stuck = [r for r in bad if r["stick_" + side] >= 0.5]
    return dict(
        cells=len(cells),
        passed=len(passed),
        false_pass=len(bad),
        fixed=len(stuck),
        families=len({FAMILY[r["type"]] for r in bad}),
        of_cells=share(len(bad), len(cells)),
        of_passed=share(len(bad), len(passed)),
        fixed_of_false=share(len(stuck), len(bad)),
    )


def reversals(groups, x, y, margin):
    """Share of within-group comparisons ordered one way by x and the other by y."""
    count = total = 0
    for rows in groups:
        for a, b in combinations(rows, 2):
            total += 1
            dx, dy = a[x] - b[x], a[y] - b[y]
            count += min(abs(dx), abs(dy)) >= margin - 1e-12 and dx * dy < 0
    return share(count, total)


def tau(rows, x, y):
    from scipy.stats import kendalltau

    value = kendalltau([r[x] for r in rows], [r[y] for r in rows]).statistic
    return None if np.isnan(value) else float(value)


def hollow_rise(first, last, rise, side="concept"):
    return (
        last[side] - first[side] >= rise - 1e-12
        and last["pair"] - first["pair"] <= FLAT
        and last["shift"] - first["shift"] <= FLAT
    )


def questions(cells):
    """Seed values for (a), (b), (c). Every training seed weighs the same."""
    pure = [r for r in cells if r["group"] == "pure"]
    seeds = sorted({r["seed"] for r in pure})
    index = {(r["bank"], r["seed"], r["lam"], r["update"], r["type"]): r for r in pure}
    for r in pure:
        twin = index.get(
            ("confirm" if r["bank"] == "v1" else "v1", *(r[k] for k in ("seed", "lam", "update")))
            + (r["type"],)
        )
        for key in ("concept", "flipped", "pair"):
            r["other_" + key] = twin[key]
    a, b, c = [], [], []
    for bank in BANKS:
        for side in ("concept", "flipped"):
            for seed in seeds:
                here = [r for r in pure if r["bank"] == bank and r["seed"] == seed]
                last = [r for r in here if r["update"] == 1000]
                scopes = {"all": last, "lambda60": [r for r in last if r["lam"] == 60]}
                scopes |= {f"type:{n}": [r for r in last if r["type"] == n] for n in CONCEPT}
                scopes["every_update"] = here
                for scope, rows in scopes.items():
                    for theta in THETAS:
                        for phi in PHIS:
                            a.append(
                                dict(
                                    bank=bank, side=side, scope=scope, theta=theta, phi=phi,
                                    seed=seed, **false_passes(rows, theta, phi, side),
                                )
                            )  # fmt: skip
                by_type = {n: [[r for r in last if r["type"] == n]] for n in CONCEPT}
                runs = {
                    n: [[index[bank, seed, m, u, n] for u in UPDATES] for m in LAMBDAS]
                    for n in CONCEPT
                }
                for kind, groups in (("lambda", by_type), ("update", runs)):
                    for scope in ("all", *CONCEPT):
                        g = sum(groups.values(), []) if scope == "all" else groups[scope]
                        taus = [v for x in g if (v := tau(x, side, "pair")) is not None]
                        tops = [
                            max(r["pair"] for r in x)
                            - np.mean([r["pair"] for r in x if r[side] == max(q[side] for q in x)])
                            for x in g
                        ]
                        for margin in MARGINS:
                            b.append(
                                dict(
                                    bank=bank, side=side, compare=kind, scope=scope,
                                    margin=margin, seed=seed,
                                    side_vs_pair=reversals(g, side, "pair", margin),
                                    average_vs_pair=reversals(g, "average", "pair", margin),
                                    minimum_vs_pair=reversals(g, "minimum", "pair", margin),
                                    noise_side=reversals(g, side, "other_" + side, margin),
                                    noise_pair=reversals(g, "pair", "other_pair", margin),
                                    tau=share(sum(taus), len(taus)),
                                    tau_groups=len(taus),
                                    wrong_choice=share(
                                        sum(t >= margin - 1e-12 for t in tops), len(tops)
                                    ),
                                    pair_lost=float(np.mean(tops)),
                                )
                            )  # fmt: skip
                for scope in ("all", *CONCEPT):
                    rows = sum(runs.values(), []) if scope == "all" else runs[scope]
                    names = [x[0]["type"] for x in rows]
                    for rise in RISES:
                        rose = [x[-1][side] - x[0][side] >= rise - 1e-12 for x in rows]
                        hollow = [hollow_rise(x[0], x[-1], rise, side) for x in rows]
                        c.append(
                            dict(
                                bank=bank, side=side, scope=scope, rise=rise, seed=seed,
                                runs=len(rows), rose=sum(rose), hollow=sum(hollow),
                                families=len(
                                    {FAMILY[n] for n, h in zip(names, hollow, strict=True) if h}
                                ),
                                of_runs=share(sum(hollow), len(rows)),
                                of_rose=share(sum(hollow), sum(rose)),
                            )
                        )  # fmt: skip
    return a, b, c


def reduce_seeds(rows, keys, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, part in groups.items():
        for metric in metrics:
            yield dict(
                zip(keys, key, strict=True),
                metric=metric,
                **seed_interval([r[metric] for r in part]),
                per_seed=" ".join(
                    "-" if r[metric] is None else format(round(r[metric], 6) + 0.0, ".4g")
                    for r in part
                ),
            )


def ending_summary(bins):
    """Pure PPO1000 by chance of ending unprompted. Pairs pool within a seed, then seeds average."""
    rows = [r for r in bins if r["group"] == "pure" and r["update"] == 1000]
    metrics = ("concept", "flipped", "pair", "same_action", "stick_concept", "free_pair")
    for bank in BANKS:
        for scope in ("lambda60", "all"):
            for name in CONCEPT:
                for low, _ in BINS:
                    groups = {}
                    for r in rows:
                        if (r["bank"], r["type"], r["end_low"]) == (bank, name, low):
                            if scope == "all" or r["lam"] == 60:
                                groups.setdefault(r["seed"], []).append(r)
                    count = {s: sum(r["pairs"] for r in g) for s, g in groups.items()}
                    for m in metrics if groups else ():
                        values = [
                            sum(r["pairs"] * r[m] for r in g) / count[s] for s, g in groups.items()
                        ]
                        yield dict(
                            bank=bank, scope=scope, type=name, end_low=low,
                            pairs=sum(count.values()), metric=m, **seed_interval(values),
                        )  # fmt: skip


def seeds_by_family(cells, event):
    """Training seeds with an event, per concept family and overall."""
    found = {f: set() for f in dict.fromkeys(FAMILY.values())}
    for r in cells:
        if event(r):
            found[FAMILY[r["type"]]].add(r["seed"])
    return {f: len(s) for f, s in found.items()} | {"any": len(set().union(*found.values()))}


def verdict_a(counts):
    """Planned decision rule over {bank: seeds_by_family} at the default thresholds."""
    if any(c["any"] <= 1 for c in counts.values()):
        return "withdraw"
    broad = all(
        c["any"] >= 4 and sum(v >= 3 for k, v in c.items() if k != "any") >= 2
        for c in counts.values()
    )
    return "support" if broad else "partial"


def verdicts(cells, b, c):
    pure = [r for r in cells if r["group"] == "pure"]
    out = {}
    for side in ("concept", "flipped"):
        final = {k: [r for r in pure if r["bank"] == k and r["update"] == 1000] for k in BANKS}
        counts = {k: seeds_by_family(v, lambda r: flagged(r, side=side)) for k, v in final.items()}
        events = {k: [r for r in v if flagged(r, side=side)] for k, v in final.items()}
        rank = {}
        for kind in ("lambda", "update"):
            for k in BANKS:
                rows = [
                    r
                    for r in b
                    if (r["bank"], r["side"], r["compare"], r["scope"], r["margin"])
                    == (k, side, kind, "all", MARGIN)
                ]
                rate = seed_interval([r["side_vs_pair"] for r in rows])
                noise = max(np.mean([r[n] for r in rows]) for n in ("noise_side", "noise_pair"))
                rank[f"{kind}_{k}"] = dict(
                    **rate,
                    noise=float(noise),
                    support=bool(rate["low"] > 0 and rate["mean"] > noise),
                )
        rising = {}
        for k in BANKS:
            rows = [r for r in c if (r["bank"], r["side"], r["rise"]) == (k, side, RISE)]
            hit = {f: set() for f in dict.fromkeys(FAMILY.values())}
            for r in rows:
                if r["scope"] != "all" and r["hollow"]:
                    hit[FAMILY[r["scope"]]].add(r["seed"])
            rising[k] = {f: len(s) for f, s in hit.items()} | {
                "any": len(set().union(*hit.values()))
            }
        out[side] = dict(
            a=verdict_a(counts),
            a_seeds=counts,
            a_events={k: len(v) for k, v in events.items()},
            a_sampled_events={
                k: sum(
                    r["sampled_" + (r["concept_side"] if side == "concept" else other(r))] >= THETA
                    and r["sampled_pair"] < PHI
                    for r in v
                )
                for k, v in final.items()
            },
            a_fixed_events={
                k: sum(r["stick_" + side] >= 0.5 for r in v) for k, v in events.items()
            },
            b=rank,
            c={"support": verdict_a(rising) == "support", "seeds": rising},
        )
    return out


# Score ---------------------------------------------------------------------------


def cross_check(cells, folders):
    """Same counts as the original scorer wherever it has scored the same file."""
    reports = {}
    for folder in folders:
        for path in sorted(folder.glob("report-*.json")):
            doc = json.loads(path.read_text())
            if doc["identity"] != "uniform":
                reports[doc["identity"]] = doc["exercises"]
    matched = set()
    for r in cells:
        if r["bank"] != "v1" or r["sha256"] not in reports:
            continue
        old = reports[r["sha256"]][r["type"]]
        new = [round(r[k] * r["pairs"]) for k in ("off", "on", "pair", "same_action", "reversed")]
        keys = ("off_hits", "on_hits", "top1_hits", "unchanged", "reversed_wrong_way")
        if new != [old[k] for k in keys] or abs(r["sampled_pair"] - old["sampled_rate"]) > 1e-5:
            raise ValueError(f"Disagrees with v1 scorer: {r['id']} {r['type']}")
        matched.add(r["sha256"])
    return len(matched)


def score(root, v1, six, output):
    keys, inputs = load_banks(root, v1)
    bank = digest(inputs)
    held = keys.pop("stay")
    size = (len(inputs["mask"]) - len(held["mask"])) // 4
    output.mkdir(parents=True, exist_ok=True)
    known = []
    for name, cases in keys.items():
        for policy, free, forced in controls(cases):
            for kind, row, _ in grade(cases, free, forced):
                known.append(dict(bank=name, policy=policy, type=kind, **row))
    write(output / "controls.csv", known)
    controlled = [(n, f) for n, _, f in controls(held)] + [("switcher", switcher(held))]
    write(
        output / "stay-controls.csv",
        [
            dict(policy=policy, type=kind, **stay_row(held, forced, kind))
            for policy, forced in controlled
            if policy != "reversed_oracle"
            for kind in CONCEPT
        ],
    )
    jobs, missing = catalog(six)
    cells, bins, files, first, waiting, stays = [], [], [], {}, [], []
    for job in jobs:
        path = root / "pred" / f"{job['id']}.npz"
        if not path.exists():
            waiting.append(job["id"])
            continue
        with np.load(path) as pred:
            if pred["bank"].item() != bank:
                raise ValueError(f"Wrong bank for {path}")
            p, identity = pred["prob"], pred["identity"].item()
        validate(p, inputs["mask"])
        if job["expected"] not in (None, identity):
            raise ValueError(f"Wrong checkpoint for {path}")
        tag = {k: job[k] for k in ("id", "group", "model", "seed", "lam", "update")}
        tag["sha256"] = identity
        files.append(
            dict(
                **tag,
                path=str(job["path"].relative_to(REPO)),
                checked_against_report=job["expected"] is not None,
                repeat_identical=job.get("repeat_identical"),
                duplicate_of=first.get(identity),
            )
        )
        first.setdefault(identity, job["id"])
        for i, (name, cases) in enumerate(keys.items()):
            free, forced = p[2 * i * size :][:size], p[(2 * i + 1) * size :][:size]
            for kind, row, parts in grade(cases, free, forced):
                cells.append(dict(**tag, bank=name, type=kind, **row))
                short = {k: v for k, v in tag.items() if k != "sha256"}
                bins.extend(
                    dict(
                        **short,
                        bank=name,
                        type=kind,
                        **{
                            k: v
                            for k, v in part.items()
                            if k in ("end_low", "end_high", "pairs", "concept", "flipped", "pair")
                            or k in ("same_action", "stick_concept", "shift", "free_pair")
                        },
                    )
                    for part in parts
                )
        for kind in CONCEPT:
            row = stay_row(held, p[4 * size :], kind)
            pair = next(r for r in reversed(cells) if (r["bank"], r["type"]) == ("confirm", kind))
            stays.append(dict(**tag, type=kind, **versus_switch(pair, row)))
    write(output / "stay-cells.csv", stays)
    metrics = [k for k, v in stays[0].items() if isinstance(v, float)]
    pure = [r for r in stays if r["group"] == "pure"]
    write(output / "stay-summary.csv", list(reduce_seeds(pure, ("type", "lam", "update"), metrics)))
    checked = cross_check(cells, (v1, six / "strategy/test"))
    write(output / "checkpoints.csv", files)
    write(output / "cells.csv", cells)
    write(output / "ending-bins.csv", bins)
    write(output / "ending-summary.csv", list(ending_summary(bins)))
    a, b, c = questions(cells)
    write(output / "false-pass-seeds.csv", a)
    write(output / "ranking-seeds.csv", b)
    write(output / "training-seeds.csv", c)
    keys_a = ("bank", "side", "scope", "theta", "phi")
    keys_b = ("bank", "side", "compare", "scope", "margin")
    summary = [
        *(
            dict(question="a", **split(r, keys_a))
            for r in reduce_seeds(a, keys_a, ("of_cells", "of_passed", "fixed_of_false"))
        ),
        *(
            dict(question="b", **split(r, keys_b))
            for r in reduce_seeds(
                b,
                keys_b,
                (
                    "side_vs_pair", "average_vs_pair", "minimum_vs_pair", "noise_side",
                    "noise_pair", "tau", "wrong_choice", "pair_lost",
                ),
            )
        ),
        *(
            dict(question="c", **split(r, ("bank", "side", "scope", "rise")))
            for r in reduce_seeds(c, ("bank", "side", "scope", "rise"), ("of_runs", "of_rose"))
        ),
    ]  # fmt: skip
    write(output / "summary.csv", summary)
    metrics = [k for k, v in cells[0].items() if isinstance(v, float) and not k.endswith("_se")]
    pure = [r for r in cells if r["group"] == "pure"]
    write(
        output / "metrics.csv",
        list(reduce_seeds(pure, ("bank", "type", "lam", "update"), metrics)),
    )
    result = dict(
        plan_defaults=dict(theta=THETA, phi=PHI, margin=MARGIN, rise=RISE, flat=FLAT),
        input_digest=bank,
        checkpoints=len(files),
        cross_checked_with_v1_scorer=checked,
        six_not_ready=missing,
        ready_but_not_inferred=waiting,
        verdicts=verdicts(cells, b, c),
    )
    (output / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def split(row, keys):
    """Collapse the setting columns so all three questions share one table."""
    head = {k: row[k] for k in ("bank", "side")}
    setting = " ".join(f"{k}={row[k]}" for k in keys if k not in head)
    return dict(**head, setting=setting, **{k: v for k, v in row.items() if k not in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "build-stay", "infer", "score"))
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/one-sided"))
    parser.add_argument("--v1", type=Path, default=Path("runs/tmp/lc-v1/test"))
    parser.add_argument("--six", type=Path, default=Path("runs/tmp/six-20261231/runs/tmp/six"))
    parser.add_argument("--output", type=Path, help="score only")
    args = parser.parse_args()
    six = REPO / args.six
    if args.command == "build":
        build(args.root)
    elif args.command == "build-stay":
        build_stay(args.root)
    elif args.command == "infer":
        predict(args.root, args.v1, six)
    else:
        score(args.root, args.v1, six, args.output or args.root / "report")


if __name__ == "__main__":
    main()
