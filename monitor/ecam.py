"""머신 부하를 1초마다 기록하고 웹 대시보드로 내보낸다. 표준 라이브러리만 쓴다.

--peer 없이 실행하면 수집기이고, --peer를 주면 다른 수집기의 기록도 받아 함께 보여준다.
수집기가 기록을 보관하므로 연결이 끊긴 구간은 다시 연결될 때 채워진다.
"""

import argparse
import json
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
KEEP = 6 * 3600
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/b612-mono.woff2": ("b612-mono.woff2", "font/woff2"),
}
# 드라이버가 알려주지 않는 CPU 최대 온도(Tjmax)
CPU_LIMITS = {"7800X3D": 89, "5600X": 95}
NVIDIA_FIELDS = (
    "index,utilization.gpu,temperature.gpu,power.draw,memory.used,clocks.sm,fan.speed"
)


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def number(text, scale=1.0):
    try:
        return round(float(text) / scale, 2)
    except (TypeError, ValueError):
        return None


class Store:
    """한 머신의 최근 기록. 시각이 늘어나는 표본만 받는다."""

    def __init__(self, name):
        self.name = name
        self.meta = None
        self.cores = []
        self.rows = deque(maxlen=KEEP)
        self.seen = None
        self.changed = threading.Condition()

    def add(self, meta, rows, cores):
        with self.changed:
            last = self.rows[-1][0] if self.rows else 0
            self.rows.extend(row for row in rows if row[0] > last)
            self.meta, self.cores = meta, cores
            self.seen = time.monotonic()
            self.changed.notify_all()

    def last(self):
        with self.changed:
            return self.rows[-1][0] if self.rows else 0

    def since(self, t):
        with self.changed:
            rows = []
            for row in reversed(self.rows):
                if row[0] <= t:
                    break
                rows.append(row)
            age = None if self.seen is None else round(time.monotonic() - self.seen, 1)
            return {
                "name": self.name,
                "meta": self.meta,
                "cores": self.cores,
                "age": age,
                "rows": rows[::-1],
            }


class Cpu:
    def __init__(self):
        info = read("/proc/cpuinfo") or ""
        name = re.search(r"model name\s*: (.+)", info)
        name = name[1] if name else "CPU"
        red = next((t for key, t in CPU_LIMITS.items() if key in name), 95)
        name = re.sub(r"AMD | \d+-Core Processor", "", name)
        self.freqs = list(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq"))
        top = [number(read(p / "cpuinfo_max_freq"), 1e6) or 0 for p in self.freqs]
        self.temp = next(
            (
                p / "temp1_input"
                for p in Path("/sys/class/hwmon").iterdir()
                if read(p / "name") in ("k10temp", "coretemp")
            ),
            None,
        )
        self.meta = {
            "id": "cpu",
            "kind": "cpu",
            "name": name,
            "memMax": round(self.memory()[0], 1),
            "clockMax": max(top, default=0) or 6,
            "amber": red - 5,
            "red": red,
            "tempName": "TCTL",
        }
        self.before = self.ticks()

    @staticmethod
    def ticks():
        out = []
        for line in (read("/proc/stat") or "").splitlines():
            if line.startswith("cpu"):
                v = [int(x) for x in line.split()[1:9]]
                out.append((sum(v), v[3] + v[4]))
        return out

    @staticmethod
    def memory():
        info = dict(re.findall(r"(\w+):\s+(\d+)", read("/proc/meminfo") or ""))
        total = int(info.get("MemTotal", 0)) / 2**20
        return total, total - int(info.get("MemAvailable", 0)) / 2**20

    def sample(self):
        now = self.ticks()
        load = [
            round(100 * (1 - (b[1] - a[1]) / (b[0] - a[0])), 1) if b[0] > a[0] else 0
            for a, b in zip(self.before, now, strict=True)
        ]
        self.before = now
        clocks = [c for p in self.freqs if (c := number(read(p / "scaling_cur_freq"), 1e6))]
        clock = round(sum(clocks) / len(clocks), 2) if clocks else None
        temp = number(read(self.temp), 1000) if self.temp else None
        row = [load[0], temp, clock, round(self.memory()[1], 2)]
        return row + [number((read("/proc/loadavg") or "x").split()[0])], load[1:]


class Amd:
    """외장 라데온 하나. 내장 그래픽은 VRAM이 작으므로 건너뛴다."""

    def __init__(self, card):
        self.dev = card / "device"
        self.hw = next((self.dev / "hwmon").iterdir())
        red = number(read(self.hw / "temp2_crit"), 1000) or 110
        product = read(self.dev / "device")
        self.meta = {
            "id": card.name,
            "kind": "gpu",
            "name": {"0x7550": "RX 9070 XT"}.get(product, f"RADEON {product}"),
            "memMax": number(read(self.dev / "mem_info_vram_total"), 2**30),
            "cap": number(read(self.hw / "power1_cap"), 1e6),
            "amber": red - 10,
            "red": red,
            "tempName": "HOTSPOT",
            "fanUnit": "RPM",
        }

    @classmethod
    def find(cls):
        cards = sorted(Path("/sys/class/drm").glob("card[0-9]"))
        size = {c: number(read(c / "device/mem_info_vram_total"), 2**30) or 0 for c in cards}
        return [cls(c) for c in cards if size[c] > 4]

    def sample(self):
        return [
            number(read(self.dev / "gpu_busy_percent")),
            number(read(self.hw / "temp2_input"), 1000),
            number(read(self.hw / "power1_average"), 1e6),
            number(read(self.dev / "mem_info_vram_used"), 2**30),
            number(read(self.hw / "freq1_input"), 1e6),
            number(read(self.hw / "fan1_input")),
        ]


class Nvidia:
    """nvidia-smi 하나를 계속 띄워 두고 출력을 읽는다."""

    def __init__(self):
        self.latest = {}
        self.metas = []
        query = ["nvidia-smi", "--format=csv,noheader,nounits"]
        try:
            static = subprocess.check_output(
                query + ["--query-gpu=index,name,memory.total,power.limit"], text=True, timeout=20
            )
            detail = subprocess.check_output(
                ["nvidia-smi", "-q", "-d", "TEMPERATURE"], text=True, timeout=20
            )
        except FileNotFoundError:
            return
        amber = re.findall(r"GPU Max Operating Temp\s*: (\d+)", detail)
        red = re.findall(r"GPU Slowdown Temp\s*: (\d+)", detail)
        for i, line in enumerate(static.strip().splitlines()):
            index, name, memory, cap = line.split(", ")
            self.metas.append(
                {
                    "id": f"gpu{index}",
                    "kind": "gpu",
                    "name": name.replace("NVIDIA GeForce ", ""),
                    "memMax": number(memory, 1024),
                    "cap": number(cap),
                    "amber": int(amber[i]) if i < len(amber) else 90,
                    "red": int(red[i]) if i < len(red) else 95,
                    "tempName": "CORE",
                    "fanUnit": "%",
                }
            )
        command = query + [f"--query-gpu={NVIDIA_FIELDS}", "-l", "1"]
        threading.Thread(target=self.follow, args=(command,), daemon=True).start()

    def follow(self, command):
        while True:
            with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
                for line in process.stdout:
                    self.parse(line)
            time.sleep(2)

    def parse(self, line):
        parts = line.strip().split(", ")
        if len(parts) != 7:
            return
        index, load, temp, power, memory, clock, fan = parts
        row = [number(x) for x in (load, temp, power)]
        row += [number(memory, 1024), number(clock), number(fan)]
        self.latest[f"gpu{index}"] = (time.monotonic(), row)

    def sample(self, key):
        seen, row = self.latest.get(key, (0, None))
        return row if row and time.monotonic() - seen < 5 else [None] * 6


def collect(store):
    nvidia, amd, cpu = Nvidia(), Amd.find(), Cpu()
    meta = [*nvidia.metas, *(a.meta for a in amd), cpu.meta]
    due = time.monotonic()
    while True:
        due = max(due + 1, time.monotonic())
        time.sleep(max(0, due - time.monotonic()))
        units = {m["id"]: nvidia.sample(m["id"]) for m in nvidia.metas}
        units.update((a.meta["id"], a.sample()) for a in amd)
        units["cpu"], cores = cpu.sample()
        store.add(meta, [[round(time.time(), 1), units]], cores)


def pull(store, url):
    """마지막으로 받은 시각 이후의 기록을 모두 받는다."""
    with urllib.request.urlopen(f"{url}/feed?since={store.last()}", timeout=8) as response:
        data = json.load(response)
    # 수집이 멈췄는데 응답만 오는 경우에는 연결된 것으로 치지 않는다
    if data["rows"]:
        store.add(data["meta"], data["rows"], data["cores"])


def follow(store, url):
    while True:
        try:
            pull(store, url)
        except (OSError, ValueError, KeyError) as error:
            print(f"{store.name}: {error!r}", flush=True)
        time.sleep(1)


def handler(stores):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def head(self, kind, length=None):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/feed":
                    since = float(parse_qs(url.query).get("since", ["0"])[0])
                    body = json.dumps(stores[-1].since(since)).encode()
                    self.head("application/json", len(body))
                    self.wfile.write(body)
                elif url.path == "/stream":
                    self.head("text/event-stream")
                    self.stream()
                elif url.path in STATIC and (HERE / STATIC[url.path][0]).exists():
                    name, kind = STATIC[url.path]
                    body = (HERE / name).read_bytes()
                    self.head(kind, len(body))
                    self.wfile.write(body)
                else:
                    self.send_error(404)
            except ValueError:
                self.send_error(400)
            except OSError:
                pass

        def stream(self):
            last = [0] * len(stores)
            while True:
                hosts = [s.since(t) for s, t in zip(stores, last, strict=True)]
                last = [h["rows"][-1][0] if h["rows"] else t for h, t in zip(hosts, last)]
                self.wfile.write(f"data: {json.dumps(hosts, separators=(',', ':'))}\n\n".encode())
                self.wfile.flush()
                # 표본이 없어도 깨어나 연결 상태를 알린다
                with stores[-1].changed:
                    stores[-1].changed.wait(1.5)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8642)
    parser.add_argument("--peer", action="append", default=[], metavar="이름=URL")
    args = parser.parse_args()

    stores = []
    for peer in args.peer:
        name, url = peer.split("=", 1)
        stores.append(Store(name))
        threading.Thread(target=follow, args=(stores[-1], url), daemon=True).start()
    stores.append(Store(args.name))
    server = ThreadingHTTPServer((args.host, args.port), handler(stores))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # 수집이 죽으면 프로세스도 끝나 systemd가 다시 띄운다
    collect(stores[-1])


if __name__ == "__main__":
    main()
