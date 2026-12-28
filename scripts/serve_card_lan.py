"""Serve the dedicated Card Head PPO1000 LAN build and keep move records off the web root."""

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

from lost_cities_jax.card_head import CardActor
from lost_cities_jax.native import load_native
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--records", type=Path, default=Path("runs/records/card060-1000"))
    args = parser.parse_args()
    model = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    net, step = load_native(args.checkpoint)
    if not isinstance(net, CardActor) or step != 128000:
        raise ValueError("Expected a Card Head PPO1000 checkpoint")
    host = f"{args.bind}:{args.port}"

    @jax.jit
    def infer(obs):
        return policy_logits(net, obs, jnp.ones((1, 96), bool))[0]

    infer(jnp.zeros((1, 501), jnp.float32)).block_until_ready()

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
                if self.path == "/api/move":
                    save_move(args.records, data, model)
                    result = {"saved": True}
                elif self.path == "/api/logits":
                    obs = np.asarray(data, dtype=np.float32)
                    if obs.shape != (501,) or not np.isfinite(obs).all():
                        return self.send_error(400)
                    result = np.asarray(infer(obs[None])).tolist()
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
