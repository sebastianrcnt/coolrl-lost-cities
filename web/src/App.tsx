import { useEffect, useMemo, useRef, useState } from "react";

import { Board } from "./components/Board";
import { Card, CardBack } from "./components/Card";
import { COLOR_NAMES, cardColor, cardName } from "./game/cards";
import {
  boardScore,
  currentHandSorted,
  encodeAction,
  legalActionMask,
  newGame,
  step,
} from "./game/engine";
import { DISCARD, DRAW_DECK, N_CARDS, PLAY, type GameState, type PlaceType } from "./game/types";
import { loadPolicy, type Policy } from "./model/policy";

type Selection = { handSlot: number | null; placeType: PlaceType | null };
const EMPTY_SELECTION: Selection = { handSlot: null, placeType: null };

function App() {
  const [state, setState] = useState<GameState>(() => newGame());
  const [history, setHistory] = useState<GameState[]>([]);
  const [selection, setSelection] = useState<Selection>(EMPTY_SELECTION);
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [modelMessage, setModelMessage] = useState("모델 로딩 중…");
  const [thinking, setThinking] = useState(false);
  const generation = useRef(0);

  const scores = useMemo(() => boardScore(state), [state]);
  const humanHand = useMemo(() => currentHandSorted(state, 0), [state]);
  const opponentHand = useMemo(() => currentHandSorted(state, 1), [state]);
  const legal = useMemo(() => legalActionMask(state), [state]);

  useEffect(() => {
    let cancelled = false;
    loadPolicy().then(({ policy: loaded, warning }) => {
      if (cancelled) return;
      setPolicy(loaded);
      setModelMessage(warning ?? `${loaded.provider.toUpperCase()} · ON-DEVICE`);
    });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!policy || state.done || state.toMove !== 1) return;
    const currentGeneration = generation.current;
    const timer = window.setTimeout(async () => {
      setThinking(true);
      try {
        const action = await policy.action(state);
        if (generation.current !== currentGeneration) return;
        setHistory((items) => [...items, state]);
        setState(step(state, action));
      } catch (error) {
        console.error("AI action failed", error);
        setModelMessage("MODEL INFERENCE ERROR");
      } finally {
        if (generation.current === currentGeneration) setThinking(false);
      }
    }, 420);
    return () => window.clearTimeout(timer);
  }, [policy, state]);

  function restart() {
    generation.current += 1;
    setState(newGame());
    setHistory([]);
    setSelection(EMPTY_SELECTION);
    setThinking(false);
  }

  function undoTurn() {
    generation.current += 1;
    if (!history.length) return;
    let index = history.length - 1;
    while (index > 0 && history[index].toMove !== 0) index -= 1;
    setState(history[index]);
    setHistory(history.slice(0, index));
    setSelection(EMPTY_SELECTION);
    setThinking(false);
  }

  function chooseCard(handSlot: number) {
    if (state.toMove !== 0 || state.done) return;
    setSelection({ handSlot, placeType: null });
  }

  function choosePlace(placeType: PlaceType) {
    if (selection.handSlot === null) return;
    setSelection({ ...selection, placeType });
  }

  function legalDraw(drawSource: number): boolean {
    if (selection.handSlot === null || selection.placeType === null) return false;
    return legal[encodeAction(selection.handSlot, selection.placeType, drawSource)];
  }

  function commit(drawSource: number) {
    if (!legalDraw(drawSource) || selection.handSlot === null || selection.placeType === null) return;
    const action = encodeAction(selection.handSlot, selection.placeType, drawSource);
    setHistory((items) => [...items, state]);
    setState(step(state, action));
    setSelection(EMPTY_SELECTION);
  }

  const selectedCard = selection.handSlot === null ? null : humanHand[selection.handSlot];
  const status = state.done
    ? scores[0] === scores[1] ? "DRAW" : scores[0] > scores[1] ? "YOU WIN" : "AI WINS"
    : state.toMove === 1 ? thinking ? "AI THINKING" : "AI TURN" : "YOUR TURN";

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">COOLRL / CLASSIC</p>
          <h1>LOST CITIES</h1>
        </div>
        <div className="topbar__status">
          <span className={`status-dot ${thinking ? "status-dot--pulse" : ""}`} />
          <div><strong>{status}</strong><small>{modelMessage}</small></div>
        </div>
        <div className="topbar__actions">
          <button className="text-button" onClick={undoTurn} disabled={!history.length}>UNDO</button>
          <button className="primary-button" onClick={restart}>NEW GAME</button>
        </div>
      </header>

      <section className="opponent-strip">
        <div className="player-label"><span>AI</span><b>{scores[1]}</b></div>
        <div className="hidden-hand">{opponentHand.map((card) => <CardBack key={card} />)}</div>
        <div className="deck-meter"><span>DECK</span><strong>{N_CARDS - state.drawPtr}</strong></div>
      </section>

      <Board state={state} />

      <section className="control-deck">
        <div className="player-label"><span>YOU</span><b>{scores[0]}</b></div>
        <div className="hand" aria-label="Your hand">
          {humanHand.map((card, index) => (
            <Card
              card={card}
              key={card}
              selected={selection.handSlot === index}
              disabled={state.toMove !== 0 || state.done}
              onClick={() => chooseCard(index)}
            />
          ))}
        </div>
        <div className="decision-panel">
          <div className="decision-panel__step">
            <span>01</span><p>{selectedCard === null ? "SELECT A CARD" : cardName(selectedCard)}</p>
          </div>
          <div className="decision-panel__buttons">
            <button
              className={selection.placeType === PLAY ? "active" : ""}
              disabled={selection.handSlot === null || !Array.from({ length: 6 }, (_, draw) => legal[encodeAction(selection.handSlot!, PLAY, draw)]).some(Boolean)}
              onClick={() => choosePlace(PLAY)}
            >PLAY</button>
            <button
              className={selection.placeType === DISCARD ? "active" : ""}
              disabled={selection.handSlot === null}
              onClick={() => choosePlace(DISCARD)}
            >DISCARD</button>
          </div>
          <div className="decision-panel__step"><span>02</span><p>CHOOSE DRAW</p></div>
          <div className="draw-buttons">
            <button disabled={!legalDraw(DRAW_DECK)} onClick={() => commit(DRAW_DECK)}>DECK</button>
            {COLOR_NAMES.map((name, color) => (
              <button
                key={name}
                className={`draw-color draw-color--${color}`}
                disabled={!legalDraw(color + 1)}
                onClick={() => commit(color + 1)}
                title={`Draw from ${name} discard pile`}
              ><span style={{ background: `var(--color-${color})` }} />{name.slice(0, 1)}</button>
            ))}
          </div>
        </div>
      </section>

      {state.done && (
        <div className="result-overlay">
          <div className="result-card"><p>ROUND COMPLETE</p><h2>{status}</h2><strong>{scores[0]} <i>:</i> {scores[1]}</strong><button onClick={restart}>PLAY AGAIN</button></div>
        </div>
      )}
    </main>
  );
}

export default App;
