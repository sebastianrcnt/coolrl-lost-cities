"""Write a dated comparison once both evaluation runs have completed."""

import argparse
import json
from pathlib import Path


def report(root, seeds=(20260715, 20260716)):
    lines = [
        "# Card Head 없는 R-NaD와 PPO 자가대국 비교",
        "",
        "[사전 계획](../plans/03-rnad.md)에 따라 같은 시드의 기본 PPO 3,000회와 비교했다. "
        "각 대전은 4,096가지 배치에서 자리를 바꾼 8,192경기다. 승률 분모에 무승부를 포함한다. "
        "±는 배치별 두 결과를 먼저 평균한 뒤 구한 95% 근사 신뢰구간의 반폭이다.",
    ]
    for seed in seeds:
        folder = root / str(seed)
        metrics = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])
        data = json.loads((folder / "evaluation.json").read_text())
        device = json.loads((folder / "config.json").read_text())["rnad"]["device"]
        if metrics["total"] != 393216000 or data["seed"] != seed:
            raise ValueError("Unexpected run")
        lines.extend(
            [
                "",
                f"## 학습 시드 {seed}",
                "",
                f"{device}에서 R-NaD로 {metrics['total']:,}행동을 학습했다. "
                f"첫 컴파일부터 마지막 갱신까지 {metrics['seconds'] / 60:.1f}분이 걸렸다.",
                "",
                "| 정책 | 상대 | 승률 | 평균 점수 차이 | 무승부 수 |",
                "|---|---|---:|---:|---:|",
            ]
        )

        def row(name, rival, game):
            if game["matches"] != 8192:
                raise ValueError("Unexpected game count")
            w, dw = game["win"]
            m, dm = game["lead"]
            lines.append(
                f"| {name} | {rival} | {w:.2%} ± {100 * dw:.2f}%p "
                f"| {m:+.2f} ± {dm:.2f} | {game['draws']} |"
            )

        names = dict(ppo="PPO", rnad="R-NaD", expert4="Expert v4", other_ppo="다른 시드 PPO")
        for model, rivals in data["direct"].items():
            for rival, game in rivals.items():
                row(names[model], names[rival], game)
        attacks = data["attacks"]
        if not attacks:
            continue
        for target in ("ppo", "rnad"):
            if attacks[target]["turns"] < 32768000:
                raise ValueError("Incomplete attacker")
            for rival in ("ppo", "rnad"):
                row(names[target] + " 전용 공격자", names[rival], attacks[target][rival])
        p, r = [max(a[t]["lead"][0] for a in attacks.values()) for t in ("ppo", "rnad")]
        lines.extend(
            [
                "",
                f"두 공격자 중 높은 평균 점수 차이는 PPO 상대 {p:+.2f}점, "
                f"R-NaD 상대 {r:+.2f}점이었다. 두 값의 차이(R-NaD − PPO)는 {r - p:+.2f}점이다.",
            ]
        )
    lines.extend(
        [
            "",
            "공격자 관점의 점수 차이가 낮을수록 이 예산에서는 방어에 유리했다. "
            "공격자 초기값 한 개로 측정한 결과라서 최적 대응에 대한 공략 가능성은 알 수 없다.",
        ]
    )
    if not attacks:
        lines[-1] = "고정 상대와의 대전만 집계했다. 전용 공격자에 대한 강건성은 측정하지 않았다."
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report(args.root)
    with args.output.open("x") as file:
        file.write(result)
