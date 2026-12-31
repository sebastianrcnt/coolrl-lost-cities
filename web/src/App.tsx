import { useEffect, useMemo, useRef, useState } from "react";

import { emptySelection as EMPTY_SELECTION, placement, previousDecision, replay, reviewSteps, timeline, type RecordEntry } from "./game/timeline";
import { Board } from "./components/Board";
import { Card, CardBack } from "./components/Card";
import { LiveScore, ResultCard, RoundOverlay } from "./components/Scoreboard";
import { cardColor, cardName } from "./game/cards";
import {
  boardScore,
  currentHandSorted,
  encodeAction,
  previewPlacement,
} from "./game/engine";
import {
  N_ROUNDS,
  matchAdvanceRound,
  matchFromOrders,
  matchLegalActionMask,
  matchStep,
  roundScore,
  type MatchState,
} from "./game/match";
import { matchFromSeed, normalizeSeed, randomSeed } from "./game/random";
import { parseSavedGame, SAVED_GAME_KEY, type SavedGame, type SavedFrame as Frame } from "./game/persistence";
import { DRAW_DECK, N_CARDS, PLAY, type PlaceType } from "./game/types";
import { opponentGroups, selectedOpponent } from "./model/catalog";
import { expertV4Action } from "./model/expertV4";
import { expertV3Action } from "./model/expertV3";
import { expertAction } from "./model/expert";
import { CopyCase } from "./components/CopyCase";
import { HintPanel, ReviewAnalysis } from "./components/Analysis";
import { useCardMotion } from "./ui/useCardMotion";
import { flushMoves, lan, lanPolicy, lateSearch, newId, opponents, recordMove, selectable, selected, updates } from "./model/lan";

/** One deal, or the classic three-round match decided on the summed total. */
export type Mode = 1 | 3;

const opponent = lan && (selectable || lateSearch) ? { ...selected, url: undefined }
  : lan ? { id: `card-060-${updates}`, name: `PPO${updates} λ.60`, url: undefined }
  : selectedOpponent(new URLSearchParams(window.location.search).get("bot"));
const bot = opponent.id;
const expert = !opponent.url;
/** LAN builds need the analysis server. Other builds analyze in the browser. */
const analyzable = selectable || !lan;
const modelName = opponent.name.toUpperCase();
const MODE_KEY = bot === "ppo" ? "lost-cities.mode" : `lost-cities.${bot}.mode`;
const SAVE_KEY = bot === "ppo" ? SAVED_GAME_KEY : `lost-cities.${bot}.game.v2`;
type Opponent = { action: (match: MatchState, seed: string) => number | Promise<number> };
const expertBot: Opponent = {
  action: ({ round }) => {
    if (bot === "expert4") return expertV4Action(round);
    if (bot === "expert3") return expertV3Action(round);
    return expertAction(round, bot === "expert2");
  },
};

function switchOpponent(bot: string) {
  const url = new URL(window.location.href);
  url.searchParams.set("bot", bot);
  url.searchParams.delete("seed");
  url.searchParams.delete("rounds");
  window.location.assign(url);
}

function loadMode(): Mode {
  const requested = new URLSearchParams(window.location.search).get("rounds");
  if (requested === "3") return 3;
  if (requested === "1") return 1;
  // The classic three-round match is the default; a stored "1" opts down to a deal.
  return window.localStorage.getItem(MODE_KEY) === "1" ? 1 : 3;
}

const HISTORY_KEY = SAVE_KEY + ".history";
function readHistory(): RecordEntry[] {
  try {
    const entries = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
    return Array.isArray(entries) ? entries.filter(e => typeof e?.seed === "string" && Array.isArray(e.actions)) : [];
  } catch { return []; }
}

const UNDO_KEY = "lost-cities.undo";

function loadUndoEnabled(): boolean {
  return window.localStorage.getItem(UNDO_KEY) === "on";
}

// Experimental, so off unless switched on. Needs the LAN server's analyst.
const ANALYSIS_KEY = "lost-cities.analysis";

type Selection = Frame["selection"];

// The hand row is centered, so the binding constraint is the score plaque
// column on the left (mirrored as a keep-out on the right to stay centered).
// Available width for the hand = viewport - 2 * (plaque right edge + gutter).
// Card geometry must mirror styles.css (.card / the max-width:1250 override).
const HAND_GUTTER = 14;
const HAND_LAYOUTS = [
  // maxWidth is the CSS breakpoint; keepOut = plaque left inset + plaque width.
  { maxWidth: 1250, cardWidth: 98, keepOut: 16 + 152, minVisible: 62 },
  { maxWidth: Infinity, cardWidth: 116, keepOut: 24 + 236, minVisible: 72 },
];

function handLayout(viewportWidth: number) {
  return HAND_LAYOUTS.find((entry) => viewportWidth <= entry.maxWidth) ?? HAND_LAYOUTS[1];
}

/** Horizontal advance per hand card: as roomy as the viewport allows, never
 *  below the readability floor, never wider than a fully-gapped hand. */
function handCardStep(viewportWidth: number, count: number): number {
  const { cardWidth, keepOut, minVisible } = handLayout(viewportWidth);
  const relaxed = cardWidth + 12;
  if (count <= 1) return relaxed;
  const available = Math.max(0, viewportWidth - 2 * (keepOut + HAND_GUTTER));
  const fitted = Math.floor((available - cardWidth) / (count - 1));
  return Math.max(minVisible, Math.min(relaxed, fitted));
}

/** A `?seed=` in the URL loads that exact deal, so a game can be shared or replayed.
 *  In match mode the seed fixes all three deals and the coin flips too, so the
 *  whole match is a pure function of it. */
function openingFrame(seed: string, mode: Mode): Frame {
  const { deckOrders, coinFlips } = matchFromSeed(seed);
  return { state: matchFromOrders(deckOrders, coinFlips, mode), selection: EMPTY_SELECTION };
}

/** Keep the address bar in sync so the current deal stays shareable. */
function publishSeed(seed: string, mode: Mode): void {
  const url = new URL(window.location.href);
  url.searchParams.set("seed", seed);
  url.searchParams.set("rounds", String(mode));
  window.history.replaceState(null, "", url);
}

function initialGame(): SavedGame {
  const requested = new URLSearchParams(window.location.search).get("seed");
  const mode = loadMode();
  const saved = parseSavedGame(window.localStorage.getItem(SAVE_KEY));
  const requestedSeed = requested === null ? null : normalizeSeed(requested);
  // A saved game only resumes into the mode it was played in.
  if (saved && saved.mode === mode && (requestedSeed === null || requestedSeed === saved.seed)) {
    return saved;
  }
  const seed = requestedSeed || randomSeed();
  return { version: 2, seed, mode, frames: [openingFrame(seed, mode)], cursor: 0, resultOpen: true };
}

function App() {
  const [initial] = useState(initialGame);
  const [seed, setSeed] = useState(initial.seed);
  const [mode, setMode] = useState<Mode>(initial.mode as Mode);
  const [frames, setFrames] = useState<Frame[]>(() => timeline(initial.frames));
  const [draft, setDraft] = useState<Selection>(initial.frames[initial.frames.length - 1].selection);
  const [review, setReview] = useState<{ frames: Frame[]; index: number; placed?: boolean; seed: string } | null>(() =>
    initial.cursor < initial.frames.length - 1 ? {
      frames: timeline(initial.frames), seed: initial.seed,
      index: timeline(initial.frames.slice(0, initial.cursor + 1)).length - 1,
    } : null);
  const [history, setHistory] = useState(readHistory);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [seedDraft, setSeedDraft] = useState("");
  const [resultOpen, setResultOpen] = useState(initial.resultOpen);
  const [gameId, setGameId] = useState(() => initial.gameId ?? newId());
  const [recordStatus, setRecordStatus] = useState("기보 자동 저장");
  const [policy, setPolicy] = useState<Opponent | null>(lan ? lanPolicy : expert ? expertBot : null);
  const [modelMessage, setModelMessage] = useState(expert ? modelName : `${modelName} 불러오는 중`);
  const [thinking, setThinking] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [viewportWidth, setViewportWidth] = useState(() => window.innerWidth);
  const [undoEnabled, setUndoEnabled] = useState(loadUndoEnabled);
  const [hintOpen, setHintOpen] = useState(true);
  const [analysis, setAnalysis] = useState(
    () => analyzable && window.localStorage.getItem(ANALYSIS_KEY) === "on");
  const generation = useRef(0);
  const { cardRef, deckRef, overlayRef, resetMotion } = useCardMotion();

  const current = frames[frames.length - 1].state;
  const match = review ? review.frames[review.index].state : current;
  /** The move whose card is on the table but whose draw is still to come. */
  const pending = review?.placed ? review.frames[review.index + 1].move : undefined;
  const selection = pending ? placement(pending.action) : review ? EMPTY_SELECTION : draft;
  const steps = useMemo(() => review ? reviewSteps(review.frames) : [], [review?.frames]);
  const step = review ? steps.findIndex(s => s.index === review.index && s.placed === !!review.placed) : -1;
  const state = match.round;
  const decision = previousDecision(frames);
  const canUndo = undoEnabled && !review && (draft.placeType !== null || decision >= 0);
  const canAct = !review && !match.done && !match.roundComplete && state.toMove === 0;
  const actions = useMemo(() => frames.flatMap(f => f.move ? [f.move.action] : []), [frames]);

  useEffect(() => { publishSeed(seed, mode); }, [seed, mode]);
  useEffect(() => { window.localStorage.setItem(MODE_KEY, String(mode)); }, [mode]);
  useEffect(() => {
    window.localStorage.setItem(UNDO_KEY, undoEnabled ? "on" : "off");
  }, [undoEnabled]);
  useEffect(() => {
    if (analyzable) window.localStorage.setItem(ANALYSIS_KEY, analysis ? "on" : "off");
  }, [analysis]);
  useEffect(() => {
    const cursor = frames.length - 1;
    const saved: SavedGame = { version: 2, gameId, seed, mode, frames: frames.map((f, i) =>
      i === cursor ? { ...f, selection: draft } : f), cursor, resultOpen };
    try { localStorage.setItem(SAVE_KEY, JSON.stringify(saved)); }
    catch { setRecordStatus("브라우저 저장 공간 부족"); }
  }, [frames, draft, mode, resultOpen, seed, gameId]);
  useEffect(() => {
    if (!actions.length) return;
    const item = { game: gameId, seed, mode, actions, done: current.done, time: new Date().toISOString() };
    const next = [item, ...readHistory().filter(e => e.game !== gameId)].slice(0, 100);
    setHistory(next);
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); }
    catch { setRecordStatus("브라우저 저장 공간 부족"); }
  }, [actions, seed, gameId, mode, current.done]);
  useEffect(() => {
    if (!lan) return;
    void flushMoves(setRecordStatus);
    const timer = window.setInterval(() => void flushMoves(setRecordStatus), 5000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    function onResize() { setViewportWidth(window.innerWidth); }
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const humanHand = useMemo(() => currentHandSorted(state, 0), [state]);
  const legal = useMemo(() => matchLegalActionMask(match), [match]);
  const selectedCard = selection.handSlot === null ? null : humanHand[selection.handSlot];
  const selectedColor = selectedCard === null ? null : cardColor(selectedCard);
  const displayState = useMemo(
    () => selection.handSlot === null || selection.placeType === null
      ? state
      : previewPlacement(state, selection.handSlot, selection.placeType),
    [selection.handSlot, selection.placeType, state],
  );
  const opponentHand = useMemo(() => currentHandSorted(displayState, 1), [displayState]);
  /** This round's board. */
  const roundScores = useMemo(() => boardScore(displayState), [displayState]);
  /** Rounds already banked plus the board in play — the number that decides a match. */
  const scores = useMemo(
    (): [number, number] => [
      match.carry[0] + roundScores[0],
      match.carry[1] + roundScores[1],
    ],
    [match.carry, roundScores],
  );

  useEffect(() => {
    const url = opponent.url;
    if (!url) return;
    let cancelled = false;
    import("./model/policy").then(module => module.loadPolicy(url)).then((loaded) => {
      if (cancelled) return;
      setPolicy(loaded);
      setModelMessage(modelName);
    }).catch((error) => {
      console.error("Model failed to load", bot, error);
      if (!cancelled) setModelMessage("모델 로드 실패 · 새로고침해 주세요");
    });
    return () => { cancelled = true; };
  }, []);

  function pushFrame(frame: Frame) {
    if (lan && frame.move) {
      try {
        recordMove(gameId, seed, current, frame.state, actions, frame.move.action);
        void flushMoves(setRecordStatus);
      } catch { setRecordStatus("기보 저장 실패 · 저장 공간 확인"); }
    }
    setDraft(EMPTY_SELECTION);
    setFrames(items => [...items, frame]);
    setResultOpen(true);
  }

  useEffect(() => {
    // No move while a finished round is being shown -- the player advances it.
    if (!policy || review || error || match.done || match.roundComplete || state.toMove !== 1) return;
    const currentGeneration = generation.current;
    const timer = window.setTimeout(async () => {
      setThinking(true);
      try {
        const action = await policy.action(match, seed);
        if (generation.current !== currentGeneration) return;
        pushFrame({
          state: matchStep(match, action),
          selection: EMPTY_SELECTION,
          move: { player: 1, action },
        });
      } catch (error) {
        if (generation.current !== currentGeneration) return;
        console.error("AI action failed", error);
        setError(true);
      } finally {
        if (generation.current === currentGeneration) setThinking(false);
      }
    }, 620);
    return () => {
      window.clearTimeout(timer);
      generation.current++;
    };
  }, [policy, review, match, seed, state.toMove, error, attempt]);

  function retry() {
    setError(false);
    setAttempt(n => n + 1);
  }

  useEffect(() => {
    if (!error || review) return;
    window.addEventListener("online", retry);
    return () => window.removeEventListener("online", retry);
  }, [error, review]);

  /** Deal the next round from the round-complete pause. */
  function advanceRound() {
    generation.current += 1;
    resetMotion();
    pushFrame({ state: matchAdvanceRound(current), selection: EMPTY_SELECTION });
  }

  /** Deal a game. Without a seed this rolls a fresh one; the same seed always
   *  reproduces the same deal, so `restart(seed)` also replays the current one. */
  function restart(nextSeed: string = randomSeed(), nextMode: Mode = mode, keepMotion = false) {
    generation.current += 1;
    if (!keepMotion) resetMotion();
    setSeed(nextSeed);
    setGameId(newId());
    setReview(null);
    setError(false);
    setMode(nextMode);
    setFrames([openingFrame(nextSeed, nextMode)]);
    setDraft(EMPTY_SELECTION);
    setSeedDraft("");
    setResultOpen(true);
    setThinking(false);
    setMenuOpen(false);
  }

  function loadSeed() {
    const requested = normalizeSeed(seedDraft);
    if (requested !== "") restart(requested);
  }

  function showReview(items = frames, gameSeed = seed, index = items.length - 1) {
    generation.current++;
    setThinking(false);
    setMenuOpen(false);
    setReview({ frames: items, index, seed: gameSeed });
  }

  function openRecord(entry: RecordEntry) {
    try { showReview(replay(entry), entry.seed, 0); }
    catch { window.alert("이 기보를 재생할 수 없습니다."); }
  }

  async function importRecord(file: File) {
    try {
      if (file.size > 1024 * 1024) throw new Error();
      openRecord(JSON.parse(await file.text()));
    } catch { window.alert("기보 JSON 파일을 확인해 주세요."); }
  }

  function seek(index: number, placed = false) {
    if (!review || index < 0 || index >= review.frames.length) return;
    if (review.frames[index].state.roundIdx !== match.roundIdx) resetMotion();
    setReview({ ...review, index, placed });
  }

  function seekStep(to: number) {
    if (steps[to]) seek(steps[to].index, steps[to].placed);
  }

  /** Continue from a frame, or from halfway into the human's next move after it. */
  function branch(items: Frame[], index: number, gameSeed: string, placed = false) {
    const target = items[index].state;
    if (target.done) return;
    // Within the same deal only the taken-back cards should move.
    const sameDeal = gameSeed === seed && target.roundIdx === match.roundIdx;
    restart(gameSeed, target.totalRounds as Mode, sameDeal);
    setFrames(items.slice(0, index + 1));
    const move = items[index + 1]?.move;
    if (placed && move?.player === 0) setDraft(placement(move.action));
  }

  /** Take back one half of a move: first the draw, then the placed card. */
  function undo() {
    if (!canUndo) return;
    if (draft.placeType !== null) setDraft(EMPTY_SELECTION);
    else branch(frames, decision, seed, true);
  }

  function chooseCard(handSlot: number) {
    if (!canAct) return;
    setDraft(selection.handSlot !== handSlot || selection.placeType !== null
      ? { handSlot, placeType: null } : EMPTY_SELECTION);
  }

  function choosePlace(placeType: PlaceType) {
    if (canAct && selection.handSlot !== null) setDraft({ ...selection, placeType });
  }

  function cancelPlace() {
    setDraft({ ...selection, placeType: null });
  }

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey || event.isComposing ||
          event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
      if (event.key === "Escape") {
        if (menuOpen) setMenuOpen(false);
        else if (review) setReview(null);
        else if (match.done) setResultOpen(false);
        else setDraft(EMPTY_SELECTION);
        return;
      }
      if (menuOpen) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        if (review) {
          event.preventDefault();
          seekStep(step + (event.key === "ArrowLeft" ? -1 : 1));
        } else if (event.key === "ArrowLeft" && canUndo && !event.repeat) {
          event.preventDefault();
          undo();
        }
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  function legalDraw(drawSource: number): boolean {
    if (!canAct || selection.handSlot === null || selection.placeType === null) return false;
    return legal[encodeAction(selection.handSlot, selection.placeType, drawSource)];
  }

  function commit(drawSource: number) {
    if (!legalDraw(drawSource) || selection.handSlot === null || selection.placeType === null) return;
    const action = encodeAction(selection.handSlot, selection.placeType, drawSource);
    pushFrame({
      state: matchStep(match, action),
      selection: EMPTY_SELECTION,
      move: { player: 0, action },
    });
  }

  // Cards actually drawn in the hand row (the selected card moves into the
  // lane preview mid-placement); spacing is derived from this rendered list so
  // the leftmost visible card never carries a stale margin.
  const renderedHand = humanHand.flatMap((card, slot) =>
    selection.placeType !== null && selection.handSlot === slot && state.toMove === 0 ? [] : [{ card, slot }],
  );
  const handCardMarginLeft =
    handCardStep(viewportWidth, renderedHand.length) - handLayout(viewportWidth).cardWidth;

  const canPlaySelected = selection.handSlot !== null && Array.from(
    { length: 6 },
    (_, draw) => legal[encodeAction(selection.handSlot!, PLAY, draw)],
  ).some(Boolean);


  const outcome = scores[0] === scores[1]
    ? "무승부"
    : scores[0] > scores[1] ? "승리" : "패배";

  const status = review
    ? `복기 · ${match.roundIdx + 1}라운드 ${state.stepCount}수 · ${pending ? `${pending.player ? "상대가" : "내가"} 카드를 놓음 · 뽑기 전` : match.done ? outcome : match.roundComplete ? "라운드 종료" : state.toMove ? "상대 차례" : "내 차례"}`
    : error ? "AI 응답 실패"
    : match.done
      ? outcome
      : match.roundComplete
        ? `${match.roundIdx + 1}라운드 종료`
        : state.toMove === 1
          ? thinking ? "상대가 생각 중이에요" : "상대 차례"
          : selection.handSlot === null
            ? "낼 카드나 버릴 카드를 고르세요"
            : selection.placeType === null
              ? `${cardName(selectedCard!)} 놓을 곳을 고르세요`
              : "카드를 뽑으세요 — 덱 또는 버림패";

  return (
    <main className="app-shell">
      <div inert={!review && (match.roundComplete || (match.done && resultOpen))}>
      <LiveScore seat="rival" detail={modelMessage} round={roundScores[1]}
        total={match.totalRounds > 1 ? scores[1] : undefined} />

      <div className="opponent-hand" aria-label="상대 손패">
        {opponentHand.map((card) => (
          state.handPublic[card]
            ? <Card mini card={card} key={card} innerRef={cardRef(card)} />
            : <CardBack key={card} innerRef={cardRef(card)} />
        ))}
      </div>

      <div className="menu-wrap">
        {lan && <span className="record-status" role="status">{recordStatus}</span>}
        <CopyCase frames={review?.frames ?? frames} index={review?.index ?? frames.length - 1} />
        <button className="menu-button" onClick={() => setMenuOpen((open) => !open)}>메뉴</button>
        {menuOpen && (
          <div className="menu-popover">
            {lan && !selectable ? <span>{lateSearch ? "F PPO3000 · 덱 10장 이하 탐색" : `Card Head PPO${updates} · λ 0.60`}</span> : <>
            <label className="opponent-label" htmlFor="opponent">대전 상대</label>
            <select
              id="opponent"
              className="opponent-select"
              value={bot}
              onChange={event => switchOpponent(event.currentTarget.value)}
            >
              {selectable ? opponents.map(({id, label}) => <option key={id} value={id}>{label}</option>)
              : Array.from(opponentGroups, ([group, entries]) => (
                <optgroup key={group} label={group}>
                  {entries.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
                </optgroup>
              ))}
            </select>
            </>}
            <button onClick={() => restart()}>새 게임</button>
            <button onClick={() => restart(seed)}>같은 시드로 다시</button>
            <div className="menu-modes" role="group" aria-label="게임 길이">
              <button
                className={mode === 3 ? "is-active" : ""}
                onClick={() => restart(randomSeed(), 3)}
              >
                3라운드 매치
              </button>
              <button
                className={mode === 1 ? "is-active" : ""}
                onClick={() => restart(randomSeed(), 1)}
              >
                단판
              </button>
            </div>
            <label className="menu-seed">
              <span>시드 · {seed}</span>
              <input
                value={seedDraft}
                placeholder="시드 입력…"
                onChange={(event) => setSeedDraft(event.target.value)}
                onKeyDown={(event) => { if (event.key === "Enter") loadSeed(); }}
                aria-label="시드로 딜 불러오기"
              />
            </label>
            <button onClick={loadSeed} disabled={normalizeSeed(seedDraft) === ""}>이 시드로 시작</button>
            <label className="menu-toggle">
              <input
                type="checkbox"
                checked={undoEnabled}
                onChange={(event) => setUndoEnabled(event.target.checked)}
              />
              <span>되돌리기 · 복기에서 이어두기</span>
            </label>
            {analyzable && <label className="menu-toggle">
              <input
                type="checkbox"
                checked={analysis}
                onChange={(event) => setAnalysis(event.target.checked)}
              />
              <span>실험 · AI 힌트와 형세 분석</span>
            </label>}
            <details className="history-list">
              <summary>이전 대국 · 이 브라우저 ({history.length})</summary>
              <label>기보 JSON 열기
                <input type="file" accept=".json,application/json" onChange={event => {
                  const file = event.currentTarget.files?.[0];
                  event.currentTarget.value = "";
                  if (file) void importRecord(file);
                }}/>
              </label>
              {history.map(entry => <button key={entry.game} onClick={() => openRecord(entry)}>
                {entry.seed} · {entry.mode}R · {entry.actions.length}수 · {entry.done ? "종료" : "진행"}<br/>
                {new Date(entry.time).toLocaleString("ko-KR")}</button>)}
            </details>
          </div>
        )}
      </div>

      {match.totalRounds === N_ROUNDS && (
        <div className="round-strip" aria-label={`${N_ROUNDS}라운드 중 ${match.roundIdx + 1}라운드`}>
          {Array.from({ length: N_ROUNDS }, (_, round) => (
            <span
              key={round}
              className={
                round < match.roundIdx ? "is-done" : round === match.roundIdx ? "is-live" : ""
              }
            >
              {round + 1}
            </span>
          ))}
          <em>누적 · 나 {scores[0]} · 상대 {scores[1]}</em>
        </div>
      )}

      <div className="table-center">
        <Board
          state={displayState}
          selectedColor={review ? null : selectedColor}
          selectedPlace={review ? null : selection.placeType}
          canPlay={canPlaySelected}
          canDraw={legalDraw}
          cardRef={cardRef}
          onChoosePlace={choosePlace}
          onCancelPlace={cancelPlace}
          onDraw={commit}
        />
      </div>

      <button
        type="button"
        className={`deck-stack ${legalDraw(DRAW_DECK) ? "is-draw-target" : ""}`}
        disabled={!legalDraw(DRAW_DECK)}
        onClick={() => commit(DRAW_DECK)}
        aria-label={`덱에서 뽑기, ${N_CARDS - state.drawPtr}장 남음`}
      >
        <CardBack innerRef={deckRef} />
        <strong>{N_CARDS - state.drawPtr}</strong>
        <span>남은 카드</span>
      </button>

      <div className="prompt-row">
        <p className={`turn-prompt ${thinking ? "turn-prompt--thinking" : ""} ${review ? "turn-prompt--review" : ""}`}>
          {status}
        </p>
        {error && !review && <button onClick={retry}>다시 시도</button>}
      </div>

      <section className="human-hand" aria-label="내 손패">
        {renderedHand.map(({ card, slot }, position) => (
          <Card
            card={card}
            key={card}
            selected={!review && selection.handSlot === slot}
            disabled={!canAct}
            onClick={() => chooseCard(slot)}
            style={position === 0 ? undefined : { marginLeft: handCardMarginLeft }}
            innerRef={cardRef(card)}
          />
        ))}
      </section>

      <LiveScore seat="human" detail={state.toMove === 0 && !match.done ? "내 차례" : "현재 점수"}
        round={roundScores[0]} total={match.totalRounds > 1 ? scores[0] : undefined} />

      {analysis && (review
        ? <ReviewAnalysis frames={review.frames} index={review.index} onSeek={seek} />
        : !match.done && <HintPanel key={gameId} match={match} position={frames.length} canAct={canAct}
            open={hintOpen} onToggle={() => setHintOpen(open => !open)} />)}

      {review ? <nav className="review-bar" aria-label="복기">
        <button onClick={() => seek(0)} disabled={!step}>처음</button>
        <button onClick={() => seekStep(step - 1)} disabled={!step}>← 이전</button>
        <input type="range" min={0} max={steps.length - 1} value={step}
          aria-label="복기 위치" onChange={e => seekStep(Number(e.target.value))}/>
        <button onClick={() => seekStep(step + 1)} disabled={step === steps.length - 1}>다음 →</button>
        <button onClick={() => seek(review.frames.length - 1)}>끝</button>
        {undoEnabled && !match.done && <button onClick={() => branch(review.frames, review.index, review.seed, review.placed)}>여기서 계속</button>}
        <button onClick={() => setReview(null)}>복기 종료</button>
      </nav> : !match.roundComplete && (!match.done || !resultOpen) && <div className="control-stack">
        {draft.handSlot !== null && <button onClick={() => setDraft(EMPTY_SELECTION)}>선택 취소</button>}
        {undoEnabled && <button onClick={undo} disabled={!canUndo}>되돌리기</button>}
        <button onClick={() => showReview()} disabled={!actions.length}>복기</button>
        {match.done && !resultOpen && <button onClick={() => setResultOpen(true)}>결과</button>}
      </div>}

      {/* Cards in flight back to the deck (undo of a draw) are re-parented here
          after React has already removed them from the table. */}
      <div className="motion-overlay" ref={overlayRef} aria-hidden="true" />
      </div>

      {!review && match.roundComplete && (
        <RoundOverlay
          state={state}
          roundIdx={match.roundIdx}
          totalRounds={mode}
          matchTotals={scores}
          onContinue={advanceRound}
          onReview={() => showReview()}
        />
      )}

      {!review && match.done && resultOpen && (
        <ResultCard
          state={state}
          outcome={outcome}
          roundHistory={mode > 1 ? match.roundHistory : [roundScore(match)]}
          totalRounds={mode}
          onClose={() => setResultOpen(false)}
          onReview={() => { setResultOpen(false); showReview(); }}
          onPlayAgain={() => restart()}
        />
      )}
    </main>
  );
}

export default App;
