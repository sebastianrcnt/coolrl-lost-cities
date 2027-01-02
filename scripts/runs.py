"""Start named runs through Pueue, keep the ones that matter and list the rest.

    uv run python scripts/runs.py start NAME --why "QUESTION" --gpu radeon --config X.yaml -- \\
        bash rocm/run.sh scripts/train.py --config {config} --snapshots 300 1000
    uv run python scripts/runs.py keep NAME --why "REASON" [--updates 300]
    uv run python scripts/runs.py stale

A run lives in runs/tmp/NAME. {run} in the command becomes that folder, and {config} a copy of
--config whose artifact_root is that folder. keep moves the run to runs/keep without its
intermediate models, and adds a line to docs/kept-runs.md. Nothing here deletes files.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TMP, KEEP, LIST = Path("runs/tmp"), Path("runs/keep"), Path("docs/kept-runs.md")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def code():
    return dict(commit=git("rev-parse", "HEAD"), changed_files=git("status", "--short").split("\n"))


def update(run, **fields):
    path = run / "run.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record | fields, indent=1, ensure_ascii=False) + "\n")
    part.replace(path)


def check(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name):
        raise SystemExit("A name has lower-case letters, digits, dots, dashes and underscores")
    return name


def reason(text):
    if not text.strip():
        raise SystemExit("--why needs the question or reason in one line")
    return " ".join(text.split())


def start(args):
    run = TMP / check(args.name)
    why = reason(args.why)
    if run.exists() or (KEEP / args.name).exists():
        raise SystemExit(f"{args.name} exists already")
    command = args.command
    if not command:
        raise SystemExit("Give the command after --")
    config = None
    if args.config:
        import yaml

        config = yaml.safe_load(args.config.read_text())
        config.setdefault("run", {})["artifact_root"] = str(run)
    elif any("{config}" in part for part in command):
        raise SystemExit("{config} needs --config")
    command = [
        x.replace("{run}", str(run)).replace("{config}", f"{run}/config.yaml") for x in command
    ]
    run.mkdir(parents=True)
    if config is not None:
        (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    update(
        run, name=args.name, why=why, gpu=args.gpu, command=command, queued=now(), status="queued"
    )
    job = shlex.join([sys.executable, "scripts/runs.py", "_job", args.name])
    queue = ["pueue", "add", "--group", args.gpu, "--label", args.name, "--print-task-id"]
    queue += ["--priority", str(args.priority), "--", job]
    try:
        task = subprocess.run(queue, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        update(run, status="not queued")
        raise SystemExit(
            f"Pueue refused the run: {getattr(error, 'stderr', '') or error}"
        ) from error
    update(run, task=task)
    print(f"{args.name}: task {task} in group {args.gpu}, log {run}/log")


def job(args):
    """Runs inside Pueue. The code is the one in the folder when the run starts."""
    run = TMP / args.name
    update(run, status="running", started=now(), code=code())
    status = 1
    try:
        with (run / "log").open("a") as log:
            command = json.loads((run / "run.json").read_text())["command"]
            status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        update(run, status="done" if status == 0 else "failed", exit=status, ended=now())
    raise SystemExit(status)


def keep(args):
    run, home = TMP / check(args.name), KEEP / args.name
    why = reason(args.why)
    record = json.loads((run / "run.json").read_text())
    if record["status"] in ("queued", "running"):
        raise SystemExit(f"{args.name} is still {record['status']}")
    if home.exists():
        raise SystemExit(f"{home} exists already")
    models = {}
    for path in run.rglob("update*"):
        if re.fullmatch(r"update\d+", path.name):
            models[path] = int(path.name[6:])
    wanted = {max(models.values(), default=0), *args.updates}
    if missing := set(args.updates) - set(models.values()):
        raise SystemExit(f"No model at update {sorted(missing)}")
    left = [path for path, n in models.items() if n not in wanted]
    KEEP.mkdir(parents=True, exist_ok=True)
    run.rename(home)
    for path in left:
        back = run / path.relative_to(run)
        back.parent.mkdir(parents=True, exist_ok=True)
        (home / path.relative_to(run)).rename(back)
    update(home, kept=now(), kept_why=why)
    if not LIST.exists():
        LIST.write_text(
            "# 남긴 모델\n\n| 이름 | GPU | 날짜 | 실험 목적 | 남긴 이유 |\n|---|---|---|---|---|\n"
        )
    cells = (args.name, record["gpu"], now()[:10], record["why"], why)
    with LIST.open("a") as out:
        out.write("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |\n")
    print(f"Kept in {home}. {len(left)} intermediate models stay in {run}. Commit {LIST}.")


def stale(args):
    """Old entries of runs/tmp, largest first. The newest file counts."""
    rows = []
    for entry in TMP.iterdir():
        files = [p.lstat() for p in [entry, *(entry.rglob("*") if entry.is_dir() else ())]]
        days = (time.time() - max(f.st_mtime for f in files)) / 86400
        if days >= args.days:
            record = entry / "run.json"
            why = json.loads(record.read_text()).get("why", "") if record.is_file() else "no label"
            rows.append((sum(f.st_size for f in files), days, entry, why))
    for size, days, entry, why in sorted(rows, reverse=True, key=lambda r: r[0]):
        print(f"{size / 1e9:8.2f} GB {days:5.0f} days  {entry}  {why}")
    print(f"{sum(r[0] for r in rows) / 1e9:8.2f} GB in {len(rows)} entries. Nothing was deleted.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("start")
    p.add_argument("name")
    p.add_argument("--why", required=True)
    p.add_argument("--gpu", required=True, choices=("radeon", "3090", "3060"))
    p.add_argument("--config", type=Path)
    p.add_argument("--priority", type=int, default=0, help="higher runs first")
    p.set_defaults(run=start)
    p = commands.add_parser("keep")
    p.add_argument("name")
    p.add_argument("--why", required=True)
    p.add_argument("--updates", type=int, nargs="+", default=[], help="intermediate models to keep")
    p.set_defaults(run=keep)
    p = commands.add_parser("stale")
    p.add_argument("--days", type=float, default=14)
    p.set_defaults(run=stale)
    p = commands.add_parser("_job")
    p.add_argument("name")
    p.set_defaults(run=job)
    argv = sys.argv[1:] if argv is None else argv
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1 :]
    args.run(args)


if __name__ == "__main__":
    main()
