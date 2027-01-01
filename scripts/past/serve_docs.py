# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py>=3,<5"]
# ///
"""Read-only research notes. Run: uv run scripts/past/serve_docs.py --bind 192.168.0.235/24"""

import argparse
import json
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Interface, IPv4Address
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from markdown_it import MarkdownIt

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "archive/2026-12-27-pre-docker"
ATTACKERS = "/docs/results/2026-12-17-attackers.md"
PAGES = {
    "/README.md": "연구 요약",
    "/docs/notes.md": "실험 기록",
    "/docs/plans/01-robustness.md": "실험 계획",
    "/docs/plans/03-rnad.md": "R-NaD 계획",
    "/docs/results/2026-12-27-rnad.md": "R-NaD 결과",
    "/docs/plans/archive/02-opening-study.md": "원정 실험 계획",
    "/docs/results/2026-12-18-openstudy.md": "원정 수와 승률",
    "/docs/results/2026-12-18-openstudy-methods.md": "원정 실험 재현",
    "/docs/results/2026-12-17-self-play.md": "기준선 결과",
    "/docs/results/2026-12-17-behavior.md": "행동 통계",
    "/docs/results/2026-12-17-opponents.md": "상대별 결과",
    "/docs/results/2026-12-18-sampled.md": "확률 선택 평가",
    "/docs/results/2026-12-18-series.md": "학습 단계별 승률",
    "/docs/results/2026-12-18-initialization.md": "초기 원정 성향 비교",
    "/docs/results/2026-12-18-rewards.md": "자가대국 보상 비교",
    "/docs/results/2026-12-18-openings.md": "원정 개시 제한",
    "/docs/results/2026-12-18-temperature.md": "행동 선택 온도",
    "/docs/results/2026-12-18-v4.md": "Expert v4 학습",
    "/docs/results/2026-12-18-response.md": "Expert v3 전용 학습",
    "/docs/results/2026-12-18-ppo3000.md": "PPO 3000",
    "/docs/results/2026-12-18-expert-v3.md": "Expert v3",
    "/docs/results/2026-12-18-expert.md": "Expert와의 대전",
    ATTACKERS: "진행 상황",
    "/docs/run.md": "실행 가이드",
    "/AGENTS.md": "작업 지침",
}
FIGURES = {
    f"/docs/results/figures/{name}.png"
    for name in ("stall", "scaling", "profit", "sweep", "opponents", "stall_rule", "series", "expert_scores",
                 "series_sample", "expert_scores_sample", "continuation", "rewards", "initialization",
                 "opening_learning", "opening_bias", "opening_sweep")
}
STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#1e3037;background:#fafaf7;font:17px/1.85 system-ui,sans-serif;word-break:keep-all;overflow-wrap:anywhere}
header{background:#113e40;color:white}
nav,main{max-width:840px;margin:auto;padding:0 24px}
nav{padding-block:22px;display:flex;align-items:center;flex-wrap:wrap;gap:8px 18px;font-size:15px}
strong{font-weight:700}
nav strong{letter-spacing:.09em;margin-right:auto}
nav a{color:#c4e0db;text-decoration:none}
nav a[aria-current]{color:white;text-decoration:underline;text-underline-offset:6px}
main{padding-block:44px 100px}
main img{display:block;width:100%;height:auto;border-radius:10px;margin:1.5em 0}
h1,h2,h3{line-height:1.35;letter-spacing:-.035em;text-wrap:balance}
h1{font-size:clamp(29px,5vw,46px);margin:0 0 22px}
h2{margin:2em 0 .7em;padding-top:1.15em;border-top:1px solid #d6deda;font-size:1.4em}
a{color:#006b62;text-underline-offset:3px}
li+li{margin-top:.45em}
details{border-top:1px solid #d6deda;margin-top:24px;padding-block:15px}
summary{cursor:pointer;color:#006b62;font-weight:700}
ul,ol{padding-left:1.4em}
table{display:block;overflow:auto;border-collapse:collapse;font-size:.9em;margin:1.7em 0}
th,td{padding:10px 14px;border-bottom:1px solid #d4dfdb;min-width:7em}
th{background:#e2eeea;color:#114943}
td[style],th[style]{white-space:nowrap;font-variant-numeric:tabular-nums}
code{font-size:.9em;background:#e6eeeb;padding:.15em .3em;border-radius:4px}
pre{overflow:auto;background:#153138;color:#ecf9f3;border-radius:8px;padding:16px;line-height:1.6}
pre code{background:none;padding:0}
@media(max-width:680px){body{font-size:16px}nav,main{padding-inline:17px}nav{gap:6px 13px;font-size:14px}nav strong{width:100%}main{padding-top:28px}}
"""


def records(path):
    if path.is_file():
        with path.open() as f:
            for line in f:
                if line.endswith("\n"):
                    yield json.loads(line)


def attacker_status(folder):
    rows = list(records(folder / "results.jsonl"))
    progress = []
    for seed in (3101, 3102, 3103):
        for model in (1000, 2000):
            logs = list(records(folder / f"vs{model}-{seed}" / "metrics.jsonl"))
            turns = int(logs[-1]["total"]) if logs else 0
            pct = min(100, 100 * turns / 131072000)
            progress.append(f"| {model:,}회 | {seed} | {turns:,} | {pct:.2f}% |")
    status = folder.with_suffix(".status")
    state = (
        "학습 및 평가 완료" if len(rows) == 48 else "진행 중" if folder.exists() else "기록 없음"
    )
    if status.exists() and status.read_text().strip() not in ("", "0"):
        state = "중단됨"
    lines = [
        f"## {state} · 대전 평가 {len(rows)} / 48",
        "",
        "| 학습 상대 | 초기값 | 공격자 턴 | 학습 진행률 |",
        "|---|---:|---:|---:|",
        *progress,
    ]
    for seed, title in ((20261224, "본 평가"), (20261225, "새 카드로 재확인")):
        group = [r for r in rows if r["eval_seed"] == seed]
        if not group:
            continue
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| 학습 상대 | 초기값 | 학습량 | 1,000회 상대 | 2,000회 상대 |",
                "|---|---:|---|---:|---:|",
            ]
        )
        entries = {}
        for r in group:
            key = (int(r["target"]), int(r["seed"]), int(r["budget"]))
            mean, margin = map(float, r["attacker_lead"])
            entries.setdefault(key, {})[int(r["opponent"])] = (
                f"{mean:+.2f} ({mean - margin:+.2f} ~ {mean + margin:+.2f})"
            )
        for (model, init, budget), v in sorted(entries.items()):
            stage = "중간" if budget == 32768000 else "최종"
            lines.append(
                f"| {model:,}회 | {init} | {stage} | {v.get(1000, '대기')} | {v.get(2000, '대기')} |"
            )
    finals = [
        r
        for r in rows
        if r["budget"] == 131072000 and r["eval_seed"] == 20261224 and r["opponent"] == r["target"]
    ]
    summary = f"**{state} · 여섯 번 중 {len(rows) // 8}번의 실험을 마쳤습니다.**"
    if finals:
        wins = sum(r["attacker_lead"][0] > 0 for r in finals)
        summary += f"\n\n최종 평가를 받은 AI {len(finals)}개 중 연습 상대에게 평균 점수로 앞선 AI는 {wins}개입니다."
    return summary, "\n".join(lines)


def render(path):
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    base = REPO if path == "/AGENTS.md" else ROOT
    source = (base / path[1:]).read_text(encoding="utf-8")
    if path == ATTACKERS:
        summary, tables = attacker_status(REPO / "runs/archive" / ROOT.name / "robust/attackers")
        source = source.replace("## 무엇을 비교하나", summary + "\n\n## 무엇을 비교하나")
    tokens = md.parse(source)
    for token in tokens:
        for item in token.children or []:
            if item.type == "link_open":
                target = urljoin(path, item.attrGet("href"))
                item.attrs = {"href": target} if target in PAGES else {}
    body = md.renderer.render(tokens, md.options, {})
    if path == ATTACKERS:
        intro, method = body.split("<h2>", 1)
        body = (
            intro
            + "<details><summary>학습 진행률과 대전 결과 보기</summary>"
            + md.render(tables)
            + "</details><details><summary>실험 방법과 표 읽는 법</summary><h2>"
            + method
            + "</details>"
        )
    menu = "".join(
        f'<a href="{url}"' + (' aria-current="page"' if url == path else "") + f">{label}</a>"
        for url, label in PAGES.items()
        if url in ("/README.md", "/docs/notes.md", ATTACKERS)
    )
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(PAGES[path])} · Lost Cities</title><style>{STYLE}a:not([href]){{color:inherit}}</style>
<header><nav><strong>LOST CITIES</strong>{menu}</nav></header><main>{body}</main></html>""".encode()


class Reader(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            path = "/README.md"
        if path in FIGURES and (ROOT / path[1:]).is_file():
            content = (ROOT / path[1:]).read_bytes()
            mime = "image/png"
        elif path in PAGES:
            content = render(path)
            mime = "text/html; charset=utf-8"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    do_HEAD = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bind", type=IPv4Interface, default="127.0.0.1/32", help="IPv4 address/prefix"
    )
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()

    class Server(ThreadingHTTPServer):
        def verify_request(self, request, client_address):
            return IPv4Address(client_address[0]) in args.bind.network

    with Server((str(args.bind.ip), args.port), Reader) as server:
        server.serve_forever()
