import { useEffect, useRef, useState, type ReactNode } from "react";

import type { MatchState } from "../game/match";
import type { SavedFrame } from "../game/persistence";
import {
  adviser, evaluate, moveLabel, policyMoves, searchMoves, type Evaluation, type Move,
} from "../model/analysis";

/** Probability gap to the analyst's first choice that counts as a disagreement. */
const GAP = 0.3;
const signed = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(0)}`;

function MoveList({ title, moves }: { title: string; moves: Move[] }) {
  return <section>
    <h3>{title}</h3>
    <ol>{moves.slice(0, 3).map(move => <li key={move.label}>
      <span>{move.label}</span>
      <b>{move.margin === null ? `${Math.round(move.p * 100)}%` : `${signed(move.margin)}점`}</b>
    </li>)}</ol>
  </section>;
}

type Disclosure = { open: boolean; onToggle: () => void };

function Panel({ label, children, open, onToggle }: Disclosure & { label: string; children: ReactNode }) {
  return <aside className="analysis-panel" aria-label={label}>
    <header>실험 · AI 분석
      <button aria-expanded={open} onClick={onToggle}>{open ? "접기" : "펼치기"}</button>
    </header>
    {/* Hidden, not unmounted, so a computed hint survives folding. */}
    <div hidden={!open}>{children}</div>
  </aside>;
}

function useSearch(match: MatchState) {
  const [moves, setMoves] = useState<Move[] | "loading" | "failed" | null>(null);
  function run() {
    setMoves("loading");
    searchMoves(match).then(setMoves, () => setMoves("failed"));
  }
  return { moves, run };
}

function SearchList({ moves }: { moves: Move[] | "loading" | "failed" | null }) {
  if (moves === null) return null;
  if (moves === "loading") return <p>{adviser} 계산 중…</p>;
  if (moves === "failed") return <p>{adviser} 추천을 가져오지 못했습니다</p>;
  const searched = moves[0].margin !== null;
  return <MoveList title={searched ? "F · 종반 탐색 (예상 최종 점수 차)" : adviser} moves={moves} />;
}

const singleNote = "분석 모델은 3라운드 매치로 학습해 단판에서는 참고만 하세요.";

/** Keep the player's choice for the match. Only the recommendations expire each turn. */
export function HintPanel({ match, position, canAct, ...disclosure }: Disclosure & {
  match: MatchState; position: number; canAct: boolean;
}) {
  const [started, setStarted] = useState(false);
  return <Panel label="AI 힌트" {...disclosure}>
    {!canAct ? <p>{match.roundComplete ? "다음 라운드 대기 중…" : "상대 차례 · 다음 수 대기 중…"}</p>
      : !started ? <button onClick={() => setStarted(true)}>힌트 보기</button>
      : <LiveHint key={position} match={match} open={disclosure.open} />}
  </Panel>;
}

function LiveHint({ match, open }: { match: MatchState; open: boolean }) {
  const [result, setResult] = useState<Evaluation | "loading" | "failed" | null>(null);
  const search = useSearch(match);
  function run() {
    setResult("loading");
    evaluate([match]).then(([first]) => setResult(first), () => setResult("failed"));
    search.run();
  }
  const requested = useRef(false);
  useEffect(() => {
    if (open && !requested.current) {
      requested.current = true;
      run();
    }
  }, [open]);
  return result === "failed"
      ? <button onClick={run}>다시 시도</button>
      : !result || result === "loading" ? <p>계산 중…</p>
      : <>
        {match.totalRounds === 3
          ? <p className="analysis-margin">예상 최종 점수 차 <b>{signed(result.margin)}</b></p>
          : <p>{singleNote}</p>}
        <MoveList title="Pure MLP PPO3000" moves={policyMoves(match, result.logits)} />
        <SearchList moves={search.moves} />
      </>;
}

function MarginChart({ frames, values, index, marks, onSeek }: {
  frames: SavedFrame[]; values: number[]; index: number; marks: number[]; onSeek: (i: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const width = 264, height = 128, pad = 6;
  const peak = Math.max(20, ...values.map(Math.abs));
  const x = (i: number) => pad + i * (width - 2 * pad) / Math.max(1, values.length - 1);
  const y = (v: number) => height / 2 - v / peak * (height / 2 - pad);
  const at = (clientX: number, box: DOMRect) => Math.max(0, Math.min(values.length - 1, Math.round(
    ((clientX - box.left) * width / box.width - pad) / (width - 2 * pad) * (values.length - 1))));
  const shown = hover ?? index;
  const { roundIdx, round } = frames[shown].state;
  return <figure className="analysis-chart">
    <figcaption>{roundIdx + 1}R {round.stepCount}수 · 예상 점수 차 <b>{signed(values[shown])}</b></figcaption>
    <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="수마다 예상 최종 점수 차"
      onPointerMove={e => setHover(at(e.clientX, e.currentTarget.getBoundingClientRect()))}
      onPointerLeave={() => setHover(null)}
      onClick={e => onSeek(at(e.clientX, e.currentTarget.getBoundingClientRect()))}>
      <line className="analysis-zero" x1={pad} x2={width - pad} y1={height / 2} y2={height / 2} />
      {frames.map((f, i) => i > 0 && f.state.roundIdx !== frames[i - 1].state.roundIdx
        ? <line key={i} className="analysis-round" x1={x(i)} x2={x(i)} y1={0} y2={height} /> : null)}
      <polyline points={values.map((v, i) => `${x(i)},${y(v)}`).join(" ")} />
      {marks.map(i => <circle key={i} className="analysis-mark" cx={x(i)} cy={y(values[i])} r={4} />)}
      <line className="analysis-cursor" x1={x(shown)} x2={x(shown)} y1={0} y2={height} />
      <circle className="analysis-point" cx={x(shown)} cy={y(values[shown])} r={4} />
      <text x={pad} y={11}>나 우세 +{peak.toFixed(0)}</text>
      <text x={pad} y={height - 3}>상대 우세</text>
    </svg>
  </figure>;
}

/** The player's recorded decision at this frame, if there is one. */
function playedAt(frames: SavedFrame[], i: number): number | null {
  const move = frames[i + 1]?.move;
  return move?.player === 0 ? move.action : null;
}

function Position({ match, evaluation, played }: {
  match: MatchState; evaluation: Evaluation; played: number | null;
}) {
  const search = useSearch(match);
  if (played === null) return <p>내가 둔 수가 있는 장면에서 추천을 비교합니다.</p>;
  const moves = policyMoves(match, evaluation.logits);
  const label = moveLabel(match, played);
  const mine = moves.find(m => m.label === label);
  return <>
    <p>내가 둔 수: {label} <b>{Math.round((mine?.p ?? 0) * 100)}%</b></p>
    <MoveList title="Pure MLP PPO3000" moves={moves} />
    {search.moves === null
      ? <button onClick={search.run}>{adviser} 추천 보기</button>
      : <SearchList moves={search.moves} />}
  </>;
}

export function ReviewAnalysis({ frames, index, onSeek }: {
  frames: SavedFrame[]; index: number; onSeek: (i: number) => void;
}) {
  const [open, setOpen] = useState(true);
  const toggle = () => setOpen(value => !value);
  const [loaded, setLoaded] = useState<{ frames: SavedFrame[]; values: Evaluation[] | null } | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let cancelled = false;
    evaluate(frames.map(f => f.state)).then(
      values => { if (!cancelled) setLoaded({ frames, values }); },
      () => { if (!cancelled) setLoaded({ frames, values: null }); });
    return () => { cancelled = true; };
  }, [frames, attempt]);
  const values = loaded?.frames === frames ? loaded.values : undefined;
  const single = frames[0].state.totalRounds !== 3;

  if (!values) return <Panel label="AI 복기 분석" open={open} onToggle={toggle}>
    {values === null
      ? <button onClick={() => { setLoaded(null); setAttempt(n => n + 1); }}>분석 다시 시도</button>
      : <p>분석 중…</p>}
  </Panel>;

  const gaps = frames.flatMap((frame, i) => {
    const played = playedAt(frames, i);
    if (played === null) return [];
    const moves = policyMoves(frame.state, values[i].logits);
    const mine = moves.find(m => m.label === moveLabel(frame.state, played));
    const gap = moves[0].p - (mine?.p ?? 0);
    return gap >= GAP ? [{ i, gap }] : [];
  });
  const when = (i: number) =>
    `${frames[i].state.roundIdx + 1}R ${frames[i].state.round.stepCount}수`;
  return <Panel label="AI 복기 분석" open={open} onToggle={toggle}>
    {single ? <p>{singleNote}</p> : <>
      <MarginChart frames={frames} values={values.map(v => v.margin)} index={index}
        marks={gaps.map(g => g.i)} onSeek={onSeek} />
      <p>초반 예측은 부정확하고 후반으로 갈수록 맞습니다.</p>
    </>}
    <Position key={index} match={frames[index].state} evaluation={values[index]}
      played={playedAt(frames, index)} />
    {gaps.length > 0 && <section>
      <h3>추천과 크게 갈린 수 (확률 차 {GAP * 100}%p 이상)</h3>
      <div className="analysis-gaps">{gaps.sort((a, b) => b.gap - a.gap).slice(0, 6).map(({ i, gap }) =>
        <button key={i} className={i === index ? "is-active" : ""} onClick={() => onSeek(i)}>
          {when(i)} · {Math.round(gap * 100)}%p
        </button>)}</div>
    </section>}
  </Panel>;
}
