"""Serve Card Head, F with late search, and optional Pure MLP opponents."""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.card_head import CardActor
from lost_cities_jax.native import load_native, load_pure_critic
from lost_cities_jax.opponents import policy_logits


def save_move(root: Path, data: dict, model: str) -> None:
    for key in ("game", "id"):
        if not re.fullmatch(r"[0-9a-f]{32}", data[key]):
            raise ValueError(key)
    actions = data["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 1200:
        raise ValueError("actions")
    if not all(type(a) is int and 0 <= a < 96 for a in actions):
        raise ValueError("action number")
    if actions[-1] != data["action"] or data["player"] not in (0, 1):
        raise ValueError("move")
    if data["before"]["round"]["toMove"] != data["player"]:
        raise ValueError("player")
    folder = root / data["game"]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = folder / f"{len(actions):04d}-{data['id']}.json"
    data.update(version=1, checkpoint=model, received=datetime.now(timezone.utc).isoformat())
    with NamedTemporaryFile("w", dir=folder, delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(stream.name, target)
    except FileExistsError:
        pass  # Retried after a missing acknowledgement.
    finally:
        Path(stream.name).unlink()


def load_policy(path: Path, updates: int, *, pure=False):
    model = hashlib.sha256(path.read_bytes()).hexdigest()
    net, step = load_native(path)
    kind = MinimalActor if pure else CardActor
    if not isinstance(net, kind) or step != 128 * updates:
        raise ValueError(f"Expected a {kind.__name__} PPO{updates} checkpoint")

    @jax.jit
    def infer(obs):
        if pure:
            # Recover the trainer's padded layout from 426 mover-visible inputs.
            x = jnp.zeros((1, 501), jnp.float32).at[:, :421].set(obs[:, :421])
            x = x.at[:, 422].set(obs[:, 421]).at[:, 454].set(obs[:, 422])
            x = x.at[:, 464:467].set(obs[:, 423:])
            return policy_logits(net.base, x, jnp.ones((1, 96), bool))[0]
        return policy_logits(net, obs, jnp.ones((1, 96), bool))[0]

    infer(jnp.zeros((1, 426 if pure else 501), jnp.float32)).block_until_ready()
    return model, infer


def load_analyst(path: Path, updates: int):
    """Pure MLP policy and critic for the experimental hints and review graph."""
    _, actor = load_policy(path, updates, pure=True)
    critic = load_pure_critic(path)
    batch = 16

    @jax.jit
    def value(obs):
        x = jnp.zeros((batch, 681), jnp.float32).at[:, :421].set(obs[:, :421])
        x = x.at[:, 422].set(obs[:, 421]).at[:, 454].set(obs[:, 422])
        x = x.at[:, 464:467].set(obs[:, 423:])
        for kernel, bias in critic[:-1]:
            x = jax.nn.relu(x @ kernel + bias)
        # The training reward is the change in score margin divided by 50.
        return 50 * (x @ critic[-1][0] + critic[-1][1])[:, 0]

    value(jnp.zeros((batch, 426), jnp.float32)).block_until_ready()

    def analyze(data):
        obs = np.asarray(data, dtype=np.float32)
        if obs.ndim != 2 or not 1 <= len(obs) <= batch or obs.shape[1] != 426:
            raise ValueError("observations")
        if not np.isfinite(obs).all():
            raise ValueError("observations")
        padded = np.zeros((batch, 426), np.float32)
        padded[: len(obs)] = obs
        return dict(
            logits=[np.asarray(actor(row[None])).tolist() for row in obs],
            values=np.asarray(value(padded))[: len(obs)].tolist(),
        )

    return analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updates", type=int, choices=(3000, 5000, 10000), default=5000)
    parser.add_argument("--search-binary", type=Path)
    parser.add_argument("--gpu")
    parser.add_argument("--previous-card", type=Path)
    parser.add_argument("--pure-dir", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--legacy-checkpoint", type=Path)
    args = parser.parse_args()
    search = None
    analyst = None
    previous = None
    pure = {}
    if args.pure_dir:
        for update in (1000, 3000):
            pure[f"pure{update}"] = load_policy(
                args.pure_dir / f"ppo{update}.bin", update, pure=True
            )
        analyst = load_analyst(args.pure_dir / "ppo3000.bin", 3000)
    if args.updates == 3000:
        from scripts.lan_search import Search
        from scripts.sets_direct import load

        if not args.search_binary or not args.gpu:
            parser.error("F requires --search-binary and --gpu")
        _, model = load(args.checkpoint, 3000)
        search = Search(args.search_binary, args.checkpoint, args.gpu)
        records = args.records or Path("runs/records/f060-3000-stock10")
        if args.previous_card:
            previous = load_policy(args.previous_card, 10000)
    else:
        model, infer = load_policy(args.checkpoint, args.updates)
        records = args.records or Path(f"runs/records/card060-{args.updates}")
    api = f"/api/{args.updates}"
    legacy = load_policy(args.legacy_checkpoint, 1000) if args.legacy_checkpoint else None
    host = f"{args.bind}:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self.reply(
                    (args.site / "index.html").read_bytes(), "text/html; charset=utf-8"
                )
            if re.fullmatch(r"/assets/[\w.-]+\.(js|css)", path):
                file = args.site / path[1:]
                if file.is_file():
                    mime = "text/css" if file.suffix == ".css" else "text/javascript"
                    return self.reply(file.read_bytes(), mime)
            self.send_error(404)

        def do_POST(self):
            if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
                return self.send_error(403)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 32768:
                    return self.send_error(413)
                data = json.loads(self.rfile.read(size))
                route = re.fullmatch(r"/api/(pure1000|pure3000)/(move|logits)", self.path)
                if route and route[1] in pure:
                    name = route[1]
                    digest, actor = pure[name]
                    if route[2] == "move":
                        if (
                            not isinstance(data, dict)
                            or data.get("opponent") != name
                            or data.get("updates") != int(name[4:])
                        ):
                            return self.send_error(409)
                        save_move(records.parent / name, data, digest)
                        result = {"saved": True}
                    else:
                        obs = np.asarray(data, dtype=np.float32)
                        if obs.shape != (426,) or not np.isfinite(obs).all():
                            return self.send_error(400)
                        result = np.asarray(actor(obs[None])).tolist()
                elif previous and self.path == "/api/10000/move":
                    if not isinstance(data, dict) or data.get("updates") != 10000:
                        return self.send_error(409)
                    save_move(Path("runs/records/card060-10000"), data, previous[0])
                    result = {"saved": True}
                elif self.path in ("/api/move", f"{api}/move"):
                    # Both versions may flush the same browser's offline queue.
                    if not isinstance(data, dict):
                        return self.send_error(400)
                    if data.get("updates") == args.updates and not data.get("opponent"):
                        save_move(records, data, model)
                    elif legacy and "updates" not in data and self.path == "/api/move":
                        save_move(Path("runs/records/card060-1000"), data, legacy[0])
                    else:
                        return self.send_error(409)
                    result = {"saved": True}
                elif search and self.path == f"{api}/action":
                    try:
                        reply = search(data)
                        # The opponent's candidates would reveal its hand.
                        result = dict(action=reply["action"], worlds=reply["worlds"])
                    except (RuntimeError, OSError) as exc:
                        self.log_error("F worker failed: %s", exc)
                        return self.send_error(503)
                elif analyst and self.path == "/api/analysis/pure":
                    result = analyst(data)
                elif analyst and search and self.path == "/api/analysis/f":
                    try:
                        result = search(data)
                    except (RuntimeError, OSError) as exc:
                        self.log_error("F worker failed: %s", exc)
                        return self.send_error(503)
                elif (
                    (not search and self.path == f"{api}/logits")
                    or (previous and self.path == "/api/10000/logits")
                    or (legacy and self.path == "/api/logits")
                ):
                    obs = np.asarray(data, dtype=np.float32)
                    if obs.shape != (501,) or not np.isfinite(obs).all():
                        return self.send_error(400)
                    if self.path == "/api/logits":
                        policy = legacy[1]
                    elif previous:
                        policy = previous[1]
                    else:
                        policy = infer
                    result = np.asarray(policy(obs[None])).tolist()
                else:
                    return self.send_error(404)
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                return self.send_error(400)
            self.reply(json.dumps(result).encode(), "application/json")

    with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
        print(f"Serving http://{host}/ model={model}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
