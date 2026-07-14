import { useEffect, useMemo, useRef, useState } from "react";

import { Board } from "./components/Board";
import { Card, CardBack } from "./components/Card";
import { cardColor, cardName } from "./game/cards";
import {
  boardScore,
  currentHandSorted,
  encodeAction,
  legalActionMask,
  previewPlacement,
  resetFromOrder,
  step,
} from "./game/engine";
import { deckOrderFromSeed, normalizeSeed, randomSeed } from "./game/random";
import { DISCARD, DRAW_DECK, N_CARDS, PLAY, type GameState, type PlaceType } from "./game/types";
import { fallbackHeuristicPolicy, loadPolicy, type Policy } from "./model/policy";

type Selection = { handSlot: number | null; placeType: PlaceType | null };
const EMPTY_SELECTION: Selection = { handSlot: null, placeType: null };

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

/** A `?seed=` in the URL loads that exact deal, so a game can be shared or replayed. */
function initialSeed(): string {
  const fromUrl = new URLSearchParams(window.location.search).get("seed");
  const seed = fromUrl === null ? "" : normalizeSeed(fromUrl);
  return seed === "" ? randomSeed() : seed;
}

function gameFromSeed(seed: string): GameState {
  return resetFromOrder(deckOrderFromSeed(seed));
}

/** Keep the address bar in sync so the current deal stays shareable. */
function publishSeed(seed: string): void {
  const url = new URL(window.location.href);
  url.searchParams.set("seed", seed);
  window.history.replaceState(null, "", url);
}

function App() {
  const [seed, setSeed] = useState<string>(initialSeed);
  const [state, setState] = useState<GameState>(() => gameFromSeed(seed));
  const [seedDraft, setSeedDraft] = useState("");
  const [history, setHistory] = useState<GameState[]>([]);
  const [selection, setSelection] = useState<Selection>(EMPTY_SELECTION);
  const [policy, setPolicy] = useState<Policy | null>(null);
  const [modelMessage, setModelMessage] = useState("LOADING FINAL PPO");
  const [thinking, setThinking] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [viewportWidth, setViewportWidth] = useState(() => window.innerWidth);
  const generation = useRef(0);

  useEffect(() => { publishSeed(seed); }, [seed]);

  useEffect(() => {
    function onResize() { setViewportWidth(window.innerWidth); }
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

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
        let action: number;
        try {
          action = await policy.action(state);
        } catch (error) {
          console.error("AI action failed; falling back to heuristic policy", error);
          const fallback = fallbackHeuristicPolicy();
          action = await fallback.action(state);
          if (generation.current !== currentGeneration) return;
          setPolicy(fallback);
          setModelMessage("HEURISTIC FALLBACK (MODEL ERROR)");
        }
        if (generation.current !== currentGeneration) return;
        setHistory((items) => [...items, state]);
        setState(step(state, action));
      } catch (error) {
        console.error("AI action failed even with heuristic fallback", error);
        setModelMessage("MODEL INFERENCE ERROR");
      } finally {
        if (generation.current === currentGeneration) setThinking(false);
      }
    }, 620);
    return () => window.clearTimeout(timer);
  }, [policy, state]);

  /** Deal a game. Without a seed this rolls a fresh one; the same seed always
   *  reproduces the same deal, so `restart(seed)` also replays the current one. */
  function restart(nextSeed: string = randomSeed()) {
    generation.current += 1;
    setSeed(nextSeed);
    setState(gameFromSeed(nextSeed));
    setSeedDraft("");
    setHistory([]);
    setSelection(EMPTY_SELECTION);
    setThinking(false);
    setMenuOpen(false);
  }

  function loadSeed() {
    const requested = normalizeSeed(seedDraft);
    if (requested !== "") restart(requested);
  }

  function undoTurn() {
    if (!history.length) return;
    generation.current += 1;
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
    setSelection((current) => {
      if (current.handSlot !== handSlot) return { handSlot, placeType: null };
      if (current.placeType !== null) return { handSlot, placeType: null };
      return EMPTY_SELECTION;
    });
  }

  function choosePlace(placeType: PlaceType) {
    if (selection.handSlot === null) return;
    setSelection({ ...selection, placeType });
  }

  function cancelPlace() {
    setSelection((current) => current.handSlot === null ? current : { ...current, placeType: null });
  }

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setSelection((current) => {
        if (current.placeType !== null) return { ...current, placeType: null };
        if (current.handSlot !== null) return EMPTY_SELECTION;
        return current;
      });
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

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

  // Cards actually drawn in the hand row (the selected card moves into the
  // lane preview mid-placement); spacing is derived from this rendered list so
  // the leftmost visible card never carries a stale margin.
  const renderedHand = humanHand.flatMap((card, slot) =>
    selection.placeType !== null && selection.handSlot === slot ? [] : [{ card, slot }],
  );
  const handCardMarginLeft =
    handCardStep(viewportWidth, renderedHand.length) - handLayout(viewportWidth).cardWidth;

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
        {opponentHand.map((card) => (
          state.handPublic[card] ? <Card compact card={card} key={card} /> : <CardBack key={card} />
        ))}
      </div>

      <div className="menu-wrap">
        <button className="menu-button" onClick={() => setMenuOpen((open) => !open)}>MENU</button>
        {menuOpen && (
          <div className="menu-popover">
            <button onClick={() => restart()}>NEW GAME</button>
            <button onClick={undoTurn} disabled={!history.length}>UNDO TURN</button>
            <label className="menu-seed">
              <span>SEED · {seed}</span>
              <input
                value={seedDraft}
                placeholder="load a seed…"
                onChange={(event) => setSeedDraft(event.target.value)}
                onKeyDown={(event) => { if (event.key === "Enter") loadSeed(); }}
                aria-label="Load a game by seed"
              />
            </label>
            <button onClick={loadSeed} disabled={normalizeSeed(seedDraft) === ""}>DEAL THIS SEED</button>
            <button onClick={() => restart(seed)}>REPLAY THIS SEED</button>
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
          onCancelPlace={cancelPlace}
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
        {renderedHand.map(({ card, slot }, position) => (
          <Card
            card={card}
            key={card}
            selected={selection.handSlot === slot}
            disabled={state.toMove !== 0 || state.done}
            onClick={() => chooseCard(slot)}
            style={position === 0 ? undefined : { marginLeft: handCardMarginLeft }}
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
            <small>SEED {seed}</small>
            <button onClick={() => restart()}>PLAY AGAIN</button>
          </div>
        </div>
      )}
    </main>
  );
}

export default App;
