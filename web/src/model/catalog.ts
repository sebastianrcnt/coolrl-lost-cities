type Opponent = {
  id: string;
  name: string;
  group: string;
  url?: string;
};

export const bundled = (name: string) => `${import.meta.env.BASE_URL}models/${name}.onnx`;
const catalog: Opponent[] = [
  ...[1, 2, 3, 4].map(version => ({
    id: version === 1 ? "expert" : `expert${version}`,
    name: `Expert v${version}`,
    group: "규칙 기반",
  })),
  { id: "ppo", name: "Borealis", group: "PPO · 웹 원본", url: bundled("borealis") },
  ...[3000, 2750, 2500, 2250, 2000, 1750, 1500, 1250, 1000, 500, 50].map(step => ({
    id: `ppo${step}`,
    name: `PPO ${step}`,
    group: "PPO · 자가대국",
    url: bundled(`ppo${step}`),
  })),
];

catalog.push({
  id: "colors3000", url: bundled("colors3000"), group: "PPO · 트랜스포머", name: "색 트랜스포머 PPO 3000",
});

const responseGroup = "PPO 3000 · Expert v3 상대 추가 학습";
const responseId = "ppo3000-expert3-1000";
catalog.push({
  id: responseId, url: bundled(responseId), group: responseGroup, name: "PPO 3000 + v3 · 1000회",
});

// Vite includes the URLs only. The browser fetches the selected network on demand.
const files = import.meta.glob<string>("./local/*.onnx", {
  query: "?url", import: "default", eager: true,
});
const local = Object.entries(files).map(([path, url]) => ({
  id: path.slice("./local/".length, -".onnx".length), url,
}));
local.sort((a, b) => {
  const split = (id: string) => id.slice(0, id.lastIndexOf("-"));
  return split(a.id).localeCompare(split(b.id)) ||
    Number(b.id.split("-").at(-1)) - Number(a.id.split("-").at(-1));
});

for (const { id, url } of local) {
  const [kind, variant, count] = id.split("-");
  if (kind === "ppo3000" && variant === "expert3") {
    catalog.push({ id, url, group: responseGroup, name: `PPO 3000 + v3 · ${count}회` });
  } else if (kind === "replay") {
    catalog.push({ id, url, group: "PPO · 행동 통계 재학습", name: `재학습 PPO ${variant}` });
  } else if (kind.startsWith("seed")) {
    const seed = kind.slice(4);
    const entropy = (Number(variant.slice(1)) / 100).toFixed(2);
    catalog.push({ id, url, group: `시드 ${seed} · 엔트로피 ${entropy}`,
      name: `${seed.slice(-4)} · ${entropy} · ${count}회` });
  } else if (kind.startsWith("vs")) {
    const target = kind.slice(2);
    catalog.push({ id, url, group: `PPO ${target} 상대 전용 · 시드별`,
      name: `vs ${target} · ${variant} · ${Number(count) / 1000000}M턴` });
  }
}

export const opponents = new Map(catalog.map(entry => [entry.id, entry]));
export const opponentGroups = new Map<string, Opponent[]>();
for (const entry of catalog) {
  const choices = opponentGroups.get(entry.group) ?? [];
  choices.push(entry);
  opponentGroups.set(entry.group, choices);
}

export function selectedOpponent(id: string | null): Opponent {
  return opponents.get(id ?? "") ?? opponents.get("ppo")!;
}
