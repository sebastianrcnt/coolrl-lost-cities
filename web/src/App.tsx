import { useEffect, useMemo, useRef, useState } from "react";

import { Board } from "./components/Board";
import { Card, CardBack } from "./components/Card";
import { cardColor, cardName } from "./game/cards";
import {
  boardScore,
  currentHandSorted,
  encodeAction,
  legalActionMask,
  newGame,
  previewPlacement,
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
  const [modelMessage, setModelMessage] = useState("LOADING FINAL PPO");
  const [thinking, setThinking] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const generation = useRef(0);

  const humanHand = useMemo(() => currentHandSorted(state, 0), [state]);
  const opponentHand = useMemo(() => currentHandSorted(state, 1), [state]);
  const legal = useMemo(() => legalActionMask(state), [state]);
  const selectedCard = selection.handSlot === null ? null : humanHand[selection.handSlot];
  const selectedColor = selectedCard === null ? null : cardColor(selectedCard);
  const displayState = useMemo(
    () => selection.handSlot === null || selection.placeType === null
      ? state
      : previewPlacement(state, selection.handSlot, selection.placeType),
    [selection, state],
  );
  const scores = useMemo(() => boardScore(displayState), [displayState]);

  useEffect(() => {
    let cancelled = false;
    loadPolicy().then(({ policy: loaded, warning }) => {
      if (cancelled) return;
      setPolicy(loaded);
      setModelMessage(warning ?? `${loaded.provider.toUpperCase()} · FINAL PPO`);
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
    }, 620);
    return () => window.clearTimeout(timer);
  }, [policy, state]);

  function restart() {
    generation.current += 1;
    setState(newGame());
    setHistory([]);
    setSelection(EMPTY_SELECTION);
    setThinking(false);
    setMenuOpen(false);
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
    setMenuOpen(false);
  }

  function chooseCard(handSlot: number) {
    if (state.toMove !== 0 || state.done) return;
    setSelection((current) => current.handSlot === handSlot ? EMPTY_SELECTION : { handSlot, placeType: null });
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

  const canPlaySelected = selection.handSlot !== null && Array.from(
    { length: 6 },
    (_, draw) => legal[encodeAction(selection.handSlot!, PLAY, draw)],
  ).some(Boolean);
  const status = state.done
    ? scores[0] === scores[1] ? "DRAW" : scores[0] > scores[1] ? "YOU WIN" : "THE RIVAL WINS"
    : state.toMove === 1 ? thinking ? "The rival is thinking ···" : "The rival's turn"
      : selection.handSlot === null ? "Play or discard a card"
        : selection.placeType === null ? `Choose a destination for ${cardName(selectedCard!)}`
          : "Draw — deck or a discard pile";

  return (
    <main className="app-shell">
      <section className="score-plaque score-plaque--rival" aria-label={`Rival score ${scores[1]}`}>
        <div><strong>THE RIVAL</strong><small>{modelMessage}</small></div><b>{scores[1]}</b>
      </section>

      <div className="opponent-hand" aria-label="Rival hand">
        {opponentHand.map((card) => <CardBack key={card} />)}
      </div>

      <div className="menu-wrap">
        <button className="menu-button" onClick={() => setMenuOpen((open) => !open)}>MENU</button>
        {menuOpen && (
          <div className="menu-popover">
            <button onClick={restart}>NEW GAME</button>
            <button onClick={undoTurn} disabled={!history.length}>UNDO TURN</button>
            <span>{policy ? `${policy.provider.toUpperCase()} POLICY` : "LOADING POLICY"}</span>
          </div>
        )}
      </div>

      <div className="table-center">
        <Board
          state={displayState}
          selectedColor={selectedColor}
          selectedPlace={selection.placeType}
          canPlay={canPlaySelected}
          canDraw={legalDraw}
          onChoosePlace={choosePlace}
          onDraw={commit}
        />
      </div>

      <button
        type="button"
        className={`deck-stack ${legalDraw(DRAW_DECK) ? "is-draw-target" : ""}`}
        disabled={!legalDraw(DRAW_DECK)}
        onClick={() => commit(DRAW_DECK)}
        aria-label={`Draw from deck, ${N_CARDS - state.drawPtr} cards left`}
      >
        <CardBack />
        <strong>{N_CARDS - state.drawPtr}</strong>
        <span>CARDS LEFT</span>
      </button>

      <p className={`turn-prompt ${thinking ? "turn-prompt--thinking" : ""}`}>{status}</p>

      <section className="human-hand" aria-label="Your hand">
        {humanHand.map((card, index) => (
          selection.placeType !== null && selection.handSlot === index ? null :
          <Card
            card={card}
            key={card}
            selected={selection.handSlot === index}
            disabled={state.toMove !== 0 || state.done}
            onClick={() => chooseCard(index)}
          />
        ))}
      </section>

      <section className="score-plaque score-plaque--human" aria-label={`Your score ${scores[0]}`}>
        <div><strong>YOU <i /></strong><small>{state.toMove === 0 && !state.done ? "YOUR TURN" : "EXPEDITION LEAD"}</small></div><b>{scores[0]}</b>
      </section>

      {state.done && (
        <div className="result-overlay">
          <div className="result-card">
            <p>ROUND COMPLETE</p><h1>{status}</h1><strong>{scores[0]} <i>:</i> {scores[1]}</strong>
            <button onClick={restart}>PLAY AGAIN</button>
          </div>
        </div>
      )}
    </main>
  );
}

export default App;
