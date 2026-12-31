// The human exam of LCSS v2. Questions come from `python -m scripts.lcss exam`.
import { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";

import { Board } from "../components/Board";
import { Card } from "../components/Card";
import { cardColor, cardValue } from "../game/cards";
import { currentHandSorted } from "../game/engine";
import { matchAdvanceRound, matchFromOrders, matchLegalActionMask, matchStep } from "../game/match";
import type { GameState } from "../game/types";
import { grade, subset, type Question, type Tally } from "./grade";
import data from "./questions.json";
import "../styles.css";
import "./exam.css";

const { sha256, questions } = data as unknown as { sha256: string; questions: Question[] };
const KEY = `lcss-exam-${sha256.slice(0, 12)}`;
const COLORS = ["빨강", "파랑", "초록", "노랑", "보라"];
const AREAS = [
  ["score", "점수 계산"], ["opening", "원정 개설"], ["timing", "카드 운영"],
  ["denial", "상대 견제"], ["finish", "마무리"],
] as const;
const LETTERS = "ABCD";

interface Saved { answers: (number | null)[]; at: number; started: boolean; submitted: string | null }
const blank = (): Saved => ({ answers: questions.map(() => null), at: 0, started: false, submitted: null });

function restore(): Saved {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "") as Saved;
    if (saved.answers.length === questions.length) return saved;
  } catch { /* First visit or no storage. */ }
  return blank();
}

/** Two rounds of discards end 0 to 0. The question is in the third. */
function position(q: Question): GameState {
  const plain = Array.from({ length: 60 }, (_, i) => i);
  let match = matchFromOrders([plain, plain, q.deck], [0, 0, q.first], 3);
  for (const action of [...Array<number>(88).fill(6), ...q.actions]) {
    if (match.roundComplete) match = matchAdvanceRound(match);
    if (!matchLegalActionMask(match)[action]) throw new Error(`Illegal move in ${q.id}`);
    match = matchStep(match, action);
  }
  if (match.round.toMove !== 0) throw new Error(`Wrong turn in ${q.id}`);
  return match.round;
}

function Rules() {
  return <details className="exam-rules">
    <summary>규칙 보기</summary>
    <ul>
      <li>내 차례에는 카드 한 장을 <b>내 원정에 내거나 버리고</b>, 한 장을 뽑습니다.</li>
      <li>원정에는 같은 색을 <b>점점 큰 숫자</b>로만 낼 수 있습니다. 투자(H)는 숫자보다 먼저 냅니다.</li>
      <li>원정 점수는 <b>숫자 합 − 20</b>입니다. 시작하지 않은 색은 0점입니다.</li>
      <li>투자 카드 1·2·3장이면 그 점수가 <b>2·3·4배</b>가 됩니다. 손해도 배가 됩니다.</li>
      <li>투자까지 세어 <b>8장 이상</b>이면 20점을 더 받습니다. 이 20점은 배로 늘지 않습니다.</li>
      <li>카드는 덱이나 버린 더미의 맨 위에서 뽑습니다. 방금 내가 버린 카드는 못 가져옵니다.</li>
      <li><b>덱의 마지막 장을 뽑는 순간</b> 라운드가 끝납니다. 손에 남은 카드는 0점입니다.</li>
    </ul>
  </details>;
}

function Table({ q }: { q: Question }) {
  const state = useMemo(() => position(q), [q]);
  return <div className="exam-table">
    <div className="exam-side">상대</div>
    <div className="exam-board">
      <Board state={state} selectedColor={null} selectedPlace={null} canPlay={false} canDraw={() => false}
        cardRef={() => () => {}} onChoosePlace={() => {}} onCancelPlace={() => {}} onDraw={() => {}} />
    </div>
    <div className="exam-side">나</div>
    <div className="exam-hand" aria-label="내 손패">
      {currentHandSorted(state, 0).map(card => <Card compact card={card} key={card} />)}
    </div>
    <dl className="exam-piles">
      <dt>버린 카드 전체</dt>
      {state.piles.map((pile, color) => pile.length > 0 && <dd key={color}>
        <b style={{ color: `var(--exam-${color})` }}>{COLORS[color]}</b>{" "}
        {[...pile].sort((a, b) => a - b).map(card => cardValue(card)).join(" ")}
      </dd>)}
    </dl>
  </div>;
}

function Facts({ q }: { q: Question }) {
  return <ul className="exam-facts">
    <li><b>내 차례</b></li>
    <li>덱 <b>{q.deck_left}장</b></li>
    <li>3라운드 중 마지막</li>
    <li>누적 점수 <b>0 : 0</b></li>
  </ul>;
}

function ask(q: Question) {
  if (q.area === "finish") return "카드를 놓고 어디서 뽑을까요?";
  const end = q.deck_left === 1 ? "덱의 마지막 장을 뽑아 라운드를 끝냅니다." : "놓은 다음에는 덱에서 뽑습니다.";
  return `${end} 어떤 카드를 놓을까요?`;
}

const points = (x: number, digits: number) => (x > 0 ? "+" : "") + x.toFixed(digits).replace("-", "−");
const percent = (a: number, b: number) => (b ? `${Math.round((100 * a) / b)}%` : "–");

function Row({ name, t }: { name: string; t: Tally }) {
  return <tr><th>{name}</th><td>{t.right} / {t.items}</td><td>{percent(t.right, t.items)}</td>
    <td>{t.setsRight} / {t.sets}</td></tr>;
}

function Result({ saved, reset }: { saved: Saved; reset: () => void }) {
  const [open, setOpen] = useState<number | null>(null);
  const [onlyWrong, setOnlyWrong] = useState(false);
  const { answers } = saved;
  const total = grade(questions, answers);
  const [asked, setAsked] = useState(false);

  function download() {
    const result = {
      exam: sha256, submitted: saved.submitted, total,
      areas: Object.fromEntries(AREAS.map(([key]) => [key, subset(questions, answers, q => q.area === key)])),
      answers: questions.map((q, i) => ({
        id: q.id, set: q.set, area: q.area, grade: q.grade,
        answer: answers[i], correct: q.answer, right: answers[i] === q.answer,
      })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `lcss-exam-${(saved.submitted ?? "").slice(0, 10)}.json`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  return <main className="exam exam-result">
    <h1>{total.items}문제 중 {total.right}문제를 맞혔습니다</h1>
    <p>문제는 <b>쌍</b>으로 되어 있었습니다. 두 국면은 한 가지만 다르고 답이 다릅니다.
      둘 다 맞혀야 그 차이를 보고 판단한 것으로 셉니다.</p>
    <table>
      <thead><tr><th>영역</th><th>맞힌 문제</th><th>정답률</th><th>맞힌 쌍</th></tr></thead>
      <tbody>
        {AREAS.map(([key, name]) => <Row key={key} name={name} t={subset(questions, answers, q => q.area === key)} />)}
      </tbody>
      <tbody>
        <Row name="계산으로 정해진 답" t={subset(questions, answers, q => q.grade === "A")} />
        <Row name="기준 플레이어가 고른 답" t={subset(questions, answers, q => q.grade === "B")} />
      </tbody>
    </table>
    <div className="exam-actions">
      <button className="exam-primary" onClick={download}>결과 저장 (JSON)</button>
      {asked
        ? <button onClick={reset}>정말 지우고 다시 풀기</button>
        : <button onClick={() => setAsked(true)}>다시 풀기</button>}
    </div>
    <h2>문제별 풀이</h2>
    <label className="exam-check"><input type="checkbox" checked={onlyWrong}
      onChange={e => setOnlyWrong(e.target.checked)} /> 틀린 문제만 보기</label>
    <ol className="exam-review">
      {questions.map((q, i) => {
        const right = answers[i] === q.answer;
        if (onlyWrong && right) return null;
        const twin = questions.findIndex((other, j) => j !== i && other.set === q.set);
        const show = open === i;
        return <li key={q.id} id={`q${i + 1}`}>
          <button className="exam-review__head" aria-expanded={show} onClick={() => setOpen(show ? null : i)}>
            <b>{i + 1}번</b>
            <span className={right ? "is-right" : "is-wrong"}>{right ? "✓ 정답" : answers[i] === null ? "– 안 풂" : "✗ 오답"}</span>
            <span>{AREAS.find(([key]) => key === q.area)![1]}</span>
            <span>정답: {q.options[q.answer].text}</span>
          </button>
          {show && <div className="exam-body">
            <Table q={q} />
            <div className="exam-panel">
              <Facts q={q} />
              <h3>{ask(q)}</h3>
              <ul className="exam-values">
                {q.options.map((o, k) => <li key={k} className={k === q.answer ? "is-answer" : ""}>
                  <b>{LETTERS[k]}. {o.text}</b>
                  <span className="exam-value">{points(o.value, q.grade === "A" ? 0 : 1)}점</span>
                  <small>{[k === q.answer ? "정답" : "", k === answers[i] ? "내 답" : "", o.why].filter(Boolean).join(" · ")}</small>
                </li>)}
              </ul>
              <p>{q.note}</p>
              <p className="exam-source">{q.grade === "A"
                ? "점수는 이 수로 늘거나 줄어드는 내 점수입니다. 규칙대로 계산했습니다."
                : `점수는 라운드가 끝났을 때 내 점수에서 상대 점수를 뺀 값의 평균입니다. 증명된 정답은 아니고, 기준 플레이어 ${q.area === "finish" ? "셋" : "둘"}이 안 보이는 카드를 1,024번씩 다르게 섞어 끝까지 둔 추정치입니다. 모두 같은 답을 고른 문제만 냈습니다.`}</p>
              {twin >= 0 && <button onClick={() => {
                setOnlyWrong(false); setOpen(twin);
                setTimeout(() => document.getElementById(`q${twin + 1}`)?.scrollIntoView({ block: "start" }));
              }}>짝 문제 {twin + 1}번 보기</button>}
            </div>
          </div>}
        </li>;
      })}
    </ol>
  </main>;
}

function Exam() {
  const [saved, setSaved] = useState(restore);
  const [asked, setAsked] = useState(false);
  const change = (next: Partial<Saved>) => setSaved(old => ({ ...old, ...next }));
  useEffect(() => {
    try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch { /* Private mode: keep it in memory. */ }
  }, [saved]);
  useEffect(() => { window.scrollTo(0, 0); }, [saved.at, saved.started, saved.submitted]);

  if (saved.submitted) return <Result saved={saved} reset={() => { setAsked(false); setSaved(blank()); }} />;
  if (!saved.started) return <main className="exam exam-intro">
    <h1>로스트 시티 시험</h1>
    <p>국면을 보고 가장 좋은 수를 고르는 객관식 {questions.length}문제입니다.</p>
    <ul>
      <li>목표는 이번 라운드가 끝났을 때 <b>내 점수 − 상대 점수</b>를 가장 크게 만드는 것입니다.</li>
      <li>보기 네 개 중 정답은 하나입니다. 보기에 없는 수는 생각하지 않아도 됩니다.</li>
      <li>상대 손패와 덱은 보이지 않습니다. 버린 카드는 전부 볼 수 있습니다.</li>
      <li>답은 제출하기 전까지 바꿀 수 있고, 이 브라우저에 저장됩니다.</li>
    </ul>
    <Rules />
    <button className="exam-primary" onClick={() => change({ started: true })}>시작하기</button>
  </main>;

  const { at, answers } = saved;
  const q = questions[at];
  const left = answers.filter(a => a === null).length;
  return <main className="exam">
    <header className="exam-head">
      <b>{at + 1} / {questions.length}</b>
      <progress max={questions.length} value={questions.length - left} aria-label="푼 문제" />
      <span>{questions.length - left}문제 풂</span>
    </header>
    <div className="exam-body">
      <Table q={q} />
      <div className="exam-panel">
        <Facts q={q} />
        <h2>{ask(q)}</h2>
        <div className="exam-options" role="radiogroup" aria-label="보기">
          {q.options.map((o, k) => <button key={`${q.id}-${k}`} role="radio" aria-checked={answers[at] === k}
            onClick={() => change({ answers: answers.map((a, i) => (i === at ? k : a)) })}>
            <b>{LETTERS[k]}</b>{o.text}
          </button>)}
        </div>
        <div className="exam-actions">
          <button disabled={at === 0} onClick={() => change({ at: at - 1 })}>이전</button>
          <button className="exam-primary" disabled={at === questions.length - 1}
            onClick={() => change({ at: at + 1 })}>다음</button>
        </div>
        <nav className="exam-nav" aria-label="문제 번호">
          {questions.map((other, i) => <button key={other.id} aria-current={i === at}
            className={answers[i] === null ? "" : "is-done"} onClick={() => change({ at: i })}>{i + 1}</button>)}
        </nav>
        {asked && left > 0
          ? <p className="exam-warn">아직 {left}문제가 남았습니다. 안 푼 문제는 틀린 것으로 셉니다.{" "}
            <button onClick={() => change({ submitted: new Date().toISOString() })}>그래도 제출</button></p>
          : <button className="exam-submit" onClick={() =>
            left ? setAsked(true) : change({ submitted: new Date().toISOString() })}>제출하고 채점하기</button>}
        <Rules />
      </div>
    </div>
  </main>;
}

createRoot(document.getElementById("root")!).render(<Exam />);
