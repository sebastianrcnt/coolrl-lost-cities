import importlib.util
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "ecam", Path(__file__).parents[1] / "monitor" / "ecam.py"
)
ecam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ecam)


def serve(store, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), ecam.handler([store]))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def stop(server):
    server.shutdown()
    server.server_close()


def test_pull_backfills_samples_recorded_during_outage():
    source, copy = ecam.Store("remote"), ecam.Store("remote")
    server = serve(source)
    port = server.server_port
    url = f"http://127.0.0.1:{port}"
    source.add([{"id": "cpu"}], [[1, {}], [2, {}]], [10])
    ecam.pull(copy, url)
    stop(server)

    source.add([{"id": "cpu"}], [[3, {}], [4, {}]], [20])
    with pytest.raises(OSError):
        ecam.pull(copy, url)
    source.add([{"id": "cpu"}], [[5, {}]], [30])

    server = serve(source, port)
    ecam.pull(copy, url)
    ecam.pull(copy, url)
    stop(server)
    assert [row[0] for row in copy.rows] == [1, 2, 3, 4, 5]
    assert copy.cores == [30]


def test_stream_starts_with_history():
    store = ecam.Store("local")
    store.add([], [[1, {}], [2, {}]], [])
    server = serve(store)
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/stream") as response:
        hosts = json.loads(response.readline().removeprefix(b"data: "))
    stop(server)
    assert [row[0] for row in hosts[0]["rows"]] == [1, 2]


def test_nvidia_line_with_missing_sensor():
    nvidia = ecam.Nvidia.__new__(ecam.Nvidia)
    nvidia.latest = {}
    nvidia.parse("1, 98, 57, 264.10, 18432, 1800, [N/A], 9501, 90\n")
    assert nvidia.sample("gpu1") == [98, 57, 264.1, 18, 1800, None, 9501, 90]
    assert nvidia.sample("gpu0") == [None] * 8
