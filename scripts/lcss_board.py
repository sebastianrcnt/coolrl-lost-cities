# ruff: noqa: E501
"""Web page with match results beside LCSS v2.1 scores.

python -m scripts.lcss_board V4.jsonl V5.json TEST.json HUMAN.json index.html
"""

import argparse
import html
import json
import math
import re
import statistics as st
from pathlib import Path

BANKS = Path(__file__).resolve().parents[1] / "configs" / "lcss-v2.1"
# key: name, group, updates
FAMILIES = {
    "v5": ("규칙 봇 V5", "bot", 0),
    "v4": ("규칙 봇 V4", "bot", 0),
    "noattn3k": ("어텐션 없는 모델", "shared", 3000),
    "attn3k": ("트랜스포머", "shared", 3000),
    "G3k": ("Deep Sets G", "shared", 3000),
    "F3k": ("Deep Sets F", "shared", 3000),
    "noattn1k": ("어텐션 없는 모델", "shared", 1000),
    "attn1k": ("트랜스포머", "shared", 1000),
    "others": ("Deep Sets G", "shared", 1000),
    "mean": ("Deep Sets C", "shared", 1000),
    "concat": ("Deep Sets F", "shared", 1000),
    "card": ("MLP + 카드별 공유 출력", "mlp", 1000),
    "standard": ("표준 MLP", "mlp", 1000),
    "pure": ("Pure MLP", "mlp", 1000),
}
TYPES = (
    ("bonus", "8장 보너스", "마지막 수", "P"),
    ("wager", "투자 배수", "마지막 수", "P"),
    ("late_open", "개설 비용", "마지막 수", "P"),
    ("low_then_high", "낮은 것부터 / 높은 것만", "덱 2~3장", "P"),
    ("stretch", "한 수 더 / 끝내기", "덱 1~2장", "P"),
    ("fetch", "가져와도 낼 수 있나", "덱 1~2장", "P"),
    ("open_small", "이어 낼 색을 작은 수로", "초반", "R"),
    ("wager_first", "핸드셰이크부터", "초반", "R"),
    ("no_skip", "건너뛰지 않기", "초반", "R"),
    ("can_pay", "20을 넘을 색만 열기", "후반", "R"),
    ("safe_discard", "안전한 카드 버리기", "중반", "R"),
    ("take_pile", "쓸 더미 카드 집기", "중반", "R"),
)


def key(run, update):
    """Family and seed of a path in the match log."""
    if m := re.search(r"/s(\d)-(\w+)/run", run):
        return m[2], m[1]
    if m := re.search(r"/(none|mean|long|meanlong)-(\d+)/", run + "/"):
        names = dict(none="attn1k", mean="noattn1k", long="attn3k", meanlong="noattn3k")
        return names[m[1]], m[2]
    return ("G3k" if "HUqpeK" in run else "F3k"), "0"


# Withdrawn after scoring: opening the strong color with a number gives up its unseen wagers, so
# "open the color with support" is not an obvious answer. The page shows the totals with it too.
WITHDRAWN = ("open_small",)


def collect(log, rival, scored, human):
    bank = json.loads((BANKS / "test.json").read_text())
    test = json.loads(scored.read_text())
    web_bank = json.loads((BANKS / "human.json").read_text())
    web = json.loads(human.read_text())
    if test["sha256"] != bank["sha256"] or web["sha256"] != web_bank["sha256"]:
        raise ValueError("The scores belong to another bank")
    wins = {}
    for line in log.read_text().splitlines():
        if line.startswith("{"):
            r = json.loads(line)
            wins.setdefault(key(r["run"], r["update"]), {})[r["opponent"]] = 100 * r["win"][0]
    for name, win in json.loads(rival.read_text()).items():
        wins.setdefault(tuple(name.split("-")), {})["expert5"] = 100 * win
    runs = []
    for name, picks in test["picks"].items():
        family, _, seed = name.partition("-")
        hit = [p == i["answer"] for p, i in zip(picks, bank["items"])]
        pairs = {}
        for h, i in zip(hit, bank["items"]):
            pairs.setdefault((i["type"], i["grade"], i["set"]), []).append(h)
        solved = {k: all(v) for k, v in pairs.items()}

        def share(keep, solved=solved):
            v = [x for k, x in solved.items() if keep(k)]
            return 100 * sum(v) / len(v)

        w = wins.get((family, seed), {})
        runs.append(
            dict(
                family=family, seed=seed, v4=w.get("expert4"), v5=w.get("expert5"),
                pair=share(lambda k: k[0] not in WITHDRAWN), full=share(lambda k: True),
                item=100 * st.mean(h for h, i in zip(hit, bank["items"]) if i["type"] not in WITHDRAWN),
                P=share(lambda k: k[1] == "P"), R=share(lambda k: k[1] == "R" and k[0] not in WITHDRAWN),
                types={t: share(lambda k, t=t: k[0] == t) for t, *_ in TYPES
                       if any(k[0] == t for k in solved)},
                web=sum(p == i["answer"] for p, i in zip(web["picks"][name], web_bank["items"])
                        if i["type"] not in WITHDRAWN),
            )
        )  # fmt: skip
    count = {}
    for i in bank["items"]:
        count.setdefault(i["type"], set()).add(i["set"])
    used = [sum(i["type"] not in WITHDRAWN for i in b["items"]) for b in (bank, web_bank)]
    return runs, {t: len(v) for t, v in count.items()}, *used


def cell(values, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return "–"
    text = f"{st.mean(values):.{digits}f}"
    return text + (f"<small> ±{st.stdev(values):.{digits}f}</small>" if len(values) > 1 else "")


def scatter(runs, rival, label):
    w, h, left, top, right, bottom = 520, 400, 48, 16, 16, 46
    x = lambda v: left + (w - left - right) * v / 100  # noqa: E731
    y = lambda v: h - bottom - (h - top - bottom) * v / 100  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label} 승률과 쌍 정답률">']
    for t in range(0, 101, 25):
        out.append(f'<line class="grid" x1="{x(0)}" x2="{x(100)}" y1="{y(t)}" y2="{y(t)}"/>')
        out.append(f'<text x="{left - 8}" y="{y(t) + 4}" text-anchor="end">{t}</text>')
        out.append(f'<text x="{x(t)}" y="{h - bottom + 18}" text-anchor="middle">{t}</text>')
    out.append(f'<text x="{x(50)}" y="{h - 8}" text-anchor="middle">{label} 상대 승률 (%)</text>')
    for r in runs:
        name, group, updates = FAMILIES[r["family"]]
        if group == "bot":
            if r["family"] != rival:
                continue
            out.append(
                f'<line class="bot" x1="{x(0)}" x2="{x(100)}" y1="{y(r["pair"])}" y2="{y(r["pair"])}"/>'
            )
            out.append(
                f'<text class="strong" x="{x(0) + 4}" y="{y(r["pair"]) - 6}">{label} 자신의 쌍 정답률 {r["pair"]:.0f}%</text>'
            )
    for r in runs:
        name, group, updates = FAMILIES[r["family"]]
        if group == "bot" or r[rival] is None:
            continue
        tip = f"{name} {updates:,}회 시드 {r['seed']}\n{label} 승률 {r[rival]:.1f}%\n쌍 정답률 {r['pair']:.1f}%"
        out.append(
            f'<g class="dot" tabindex="0" data-tip="{html.escape(tip)}"><circle class="hit" cx="{x(r[rival]):.1f}" '
            f'cy="{y(r["pair"]):.1f}" r="11"/><circle class="{group}{" old" if updates == 1000 else ""}" '
            f'cx="{x(r[rival]):.1f}" cy="{y(r["pair"]):.1f}" r="5"/></g>'
        )
    return "\n".join([*out, "</svg>"])


def page(runs, count, items, web_items):
    by = {f: [r for r in runs if r["family"] == f] for f in FAMILIES}
    by = {f: v for f, v in by.items() if v}
    learned = [r for r in runs if FAMILIES[r["family"]][1] != "bot"]
    when = lambda u: f"{u:,}회" if u else "–"  # noqa: E731
    section = {"bot": "규칙 봇", 3000: "3,000회 학습", 1000: "1,000회 학습"}
    rows, heat, seeds, last = [], [], [], None
    shown = [t for t in TYPES if t[0] in count and t[0] not in WITHDRAWN]
    for f, v in by.items():
        name, group, updates = FAMILIES[f]
        part = section["bot" if group == "bot" else updates]
        if part != last:
            rows.append(f'<tr class="part"><th colspan="10">{part}</th></tr>')
            heat.append(f'<tr class="part"><th colspan="{len(shown) + 1}">{part}</th></tr>')
            last = part
        mark = f'<i class="key {group}{" old" if updates == 1000 else ""}"></i>'
        rows.append(
            f"<tr><th>{mark}{name}</th><td>{len(v) if group != 'bot' else '–'}</td>"
            + "".join(f"<td>{cell([r[k] for r in v])}</td>" for k in ("v4", "v5"))
            + f"<td class=main>{cell([r['pair'] for r in v])}</td>"
            + "".join(f"<td>{cell([r[k] for r in v])}</td>" for k in ("P", "R", "item", "full"))
            + f"<td>{cell([r['web'] for r in v])}</td></tr>"
        )
        cells = []
        for t, *_ in shown:
            m = st.mean(r["types"][t] for r in v)
            cells.append(
                f'<td class="h{" dark" if m > 55 else ""}" style="--m:{m:.0f}%">{m:.0f}</td>'
            )
        heat.append(f"<tr><th>{name}</th>{''.join(cells)}</tr>")
        if group != "bot":
            for r in v:
                seeds.append(
                    f"<tr><th>{name}</th><td>{when(updates)}</td><td>{r['seed']}</td>"
                    + "".join(f"<td>{r[k]:.1f}</td>" if r[k] is not None else "<td>–</td>"
                              for k in ("v4", "v5", "pair", "P", "R", "item"))
                    + f"<td>{r['web']}</td></tr>"
                )  # fmt: skip
    total = sum(v for t, v in count.items() if t not in WITHDRAWN)
    half = 196 * math.sqrt(0.25 / total)
    return f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>대국 성적과 LCSS v2.1</title><style>{CSS}</style>
<main class="viz-root">
<h1>대국 성적과 LCSS v2.1</h1>
<p>LCSS v2.1은 국면을 보고 보기 네 개 중 최선을 고르는 시험입니다. 정답은 계산·논증과 명백한 원칙으로만 정했고
V4, V5와 학습 모델은 쓰지 않았습니다. 평가용은 {total}쌍, {items}문제입니다.</p>
<p><b>쌍 정답률</b>은 한 가지만 다르고 정답이 바뀌는 두 국면을 모두 맞힌 비율입니다. 찍으면 6.25%입니다.</p>
<p class="warn"><b>한 유형을 뺐습니다.</b> "이어 낼 카드가 있는 색을 작은 수로 열기"(20쌍)는 V4만 모두 맞히고 나머지는 거의 다 틀렸습니다.
살펴보니 강한 색은 아직 안 나온 핸드셰이크를 기다리며 아껴 둔다는 반론이 타당해 명백한 정답이 아니었습니다. 채점 뒤에 뺀 것이라 포함한 점수도 표에 남깁니다.</p>
<h2>종합표</h2>
<div class="wide"><table><thead><tr><th rowspan="2">모델</th><th rowspan="2">시드 수</th><th colspan="2">대국 승률 (%)</th>
<th colspan="5">LCSS v2.1 (%)</th><th rowspan="2">사람용<br>{web_items}문제 중</th></tr>
<tr><th>V4 상대</th><th>V5 상대</th><th>쌍 정답률</th><th>계산·논증 쌍</th><th>원칙 쌍</th><th>문제 정답률</th><th>뺀 유형 포함</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="note">시드 평균 ± 표준편차입니다. 시드가 하나면 편차가 없습니다. V4 대국은 모든 모델이 같은 배분으로 8,192경기씩 새로 두었습니다.
V5 대국은 1,024경기씩이며, 전에 둔 기록이 섞여 배분과 장비가 같지 않습니다. 무승부는 이긴 것으로 세지 않았습니다. 대국에서는 확률대로 수를 뽑고 시험에서는 보기 중 확률이 가장 높은 수를 고릅니다.
모델 하나의 쌍 정답률에는 문제 표본 때문에 최대 약 ±{half:.0f}%p의 오차가 있습니다.</p>
<h2>대국을 잘하면 시험도 잘 볼까</h2>
<p class="legend"><span><i class="key shared"></i>색 공유 구조 3,000회</span><span><i class="key shared old"></i>색 공유 구조 1,000회</span>
<span><i class="key mlp old"></i>MLP 계열 1,000회</span><span><i class="line"></i>규칙 봇</span></p>
<div class="two"><figure>{scatter(runs, "v4", "V4")}</figure><figure>{scatter(runs, "v5", "V5")}</figure></div>
<p class="note">점 하나가 학습 시드 하나입니다. 세로축은 쌍 정답률(%)입니다. 점에 올리거나 누르면 값이 나옵니다.</p>
<h2>유형별 쌍 정답률 (%)</h2>
<div class="wide"><table class="heat"><thead><tr><th>모델</th>{"".join(f"<th>{n}<small>{when_} · {count[t]}쌍</small></th>" for t, n, when_, _ in shown)}</tr></thead>
<tbody>{"".join(heat)}</tbody></table></div>
<p class="note">왼쪽 {sum(t[3] == "P" for t in shown)}개는 계산·논증, 오른쪽 {sum(t[3] == "R" for t in shown)}개는 원칙으로 정답을 정했습니다. 유형마다 쌍이 적어 작은 차이는 의미가 없습니다.</p>
<details><summary>시드별 값 ({len(learned)}개 모델)</summary><div class="wide"><table><thead><tr><th>모델</th><th>학습</th><th>시드</th><th>V4 승률</th><th>V5 승률</th>
<th>쌍 정답률</th><th>계산·논증</th><th>원칙</th><th>문제 정답률</th><th>사람용</th></tr></thead><tbody>{"".join(seeds)}</tbody></table></div></details>
<div id="tip" role="status" hidden></div></main><script>{JS}</script></html>"""


CSS = """
.viz-root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#666;--line:#ddd;--shared:#257de0;--mlp:#f47230;--bot:#00836a;--heat:#257de0}
@media(prefers-color-scheme:dark){.viz-root{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#a5a5a5;--line:#3b3b3b;--shared:#338ced;--mlp:#e76624;--bot:#00a888;--heat:#338ced}}
html{background:light-dark(#fff,#191919);color-scheme:light dark}body{margin:0}
main{max-width:1120px;margin:auto;padding:28px 20px 60px;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,"Noto Sans KR",sans-serif}
h1{font-size:28px;margin:0 0 12px}h2{font-size:20px;margin:36px 0 10px}p{margin:6px 0;max-width:78ch}.note{color:var(--soft);font-size:14px}
.warn{border-left:3px solid var(--mlp);padding-left:12px;margin-top:14px}.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px}
th,td{padding:7px 9px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}tbody th,thead th:first-child{text-align:left;font-weight:500}
thead th{font-weight:600;vertical-align:bottom;font-size:14px}.part th{color:var(--soft);padding-top:16px;font-size:13px}td small{color:var(--soft)}.main{font-weight:700}
.heat th small{display:block;font-weight:400;color:var(--soft)}.heat thead th{white-space:normal;min-width:54px;padding:7px 4px;text-align:center}.heat thead th:first-child{text-align:left}
.heat td.h{text-align:center;padding:7px 2px;border:2px solid var(--bg);background:color-mix(in srgb,var(--heat) var(--m),var(--bg))}.heat td.dark{color:#fff}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:20px}figure{margin:0}svg{width:100%;height:auto}svg text{fill:var(--soft);font-size:13px}svg .strong{fill:var(--ink)}
.grid{stroke:var(--line)}.bot{stroke:var(--bot);stroke-width:2;stroke-dasharray:6 4}circle.shared{fill:var(--shared);stroke:var(--bg);stroke-width:1.5}circle.mlp{fill:var(--mlp);stroke:var(--bg);stroke-width:1.5}
circle.old{fill:var(--bg);stroke-width:2}circle.shared.old{stroke:var(--shared)}circle.mlp.old{stroke:var(--mlp)}.hit{fill:transparent}.dot:focus{outline:none}.dot:focus circle:last-child,.dot:hover circle:last-child{r:7px}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px}.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;box-sizing:border-box;border:2px solid}
.key.shared{background:var(--shared);border-color:var(--shared)}.key.mlp{background:var(--mlp);border-color:var(--mlp)}.key.bot{background:var(--bot);border-color:var(--bot)}.key.old{background:transparent}
.line{display:inline-block;width:22px;border-top:2px dashed var(--bot);margin-right:8px;vertical-align:middle}
details{margin-top:28px}summary{cursor:pointer;font-weight:600}#tip{position:fixed;background:var(--ink);color:var(--bg);padding:8px 11px;border-radius:6px;font-size:13px;white-space:pre-line;pointer-events:none}
"""
JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.dot').forEach(d=>{const show=()=>{const b=d.getBoundingClientRect();tip.textContent=d.dataset.tip;tip.hidden=false;
tip.style.left=Math.max(8,Math.min(innerWidth-tip.offsetWidth-8,b.left+b.width/2+12))+'px';tip.style.top=Math.max(8,b.top-tip.offsetHeight)+'px'};
const hide=()=>tip.hidden=true;d.addEventListener('pointerenter',show);d.addEventListener('pointerleave',hide);d.addEventListener('focus',show);d.addEventListener('blur',hide)});
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("matches", type=Path)
    parser.add_argument("rival", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("human", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs, *rest = collect(args.matches, args.rival, args.test, args.human)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page(runs, *rest))
    print(args.output, len(runs), "models")


if __name__ == "__main__":
    main()
