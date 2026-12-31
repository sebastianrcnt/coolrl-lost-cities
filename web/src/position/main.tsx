// Positions from a benchmark or a game record, drawn with the board of the game.
// scripts/show_position.py passes them as JSON in the URL hash. Development only.
import { createRoot } from "react-dom/client";

import { Board } from "../components/Board";
import { Card } from "../components/Card";
import { cardColor, cardValue } from "../game/cards";
import { boardScore, currentHandSorted, encodeAction, legalActionMask, previewPlacement } from "../game/engine";
import { matchAdvanceRound, matchFromOrders, matchLegalActionMask, matchStep } from "../game/match";
import { matchFromSeed } from "../game/random";
import { DISCARD, N_CARDS, PLAY, type GameState } from "../game/types";
import "../styles.css";
import "./position.css";

interface View {
  title: string;
  /** Either explicit deals or the seed of a web game. */
  orders?: number[][];
  coins?: number[];
  seed?: string;
  rounds: number;
  actions: number[];
  /** Probability of each of the 96 moves by model name. */
  models?: Record<string, number[]>;
}

const PLACES = [PLAY, DISCARD] as const;
const NAMES = ["빨강", "파랑", "초록", "노랑", "보라"];
const signed = (x: number) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x)}`;
const label = (card: number) => `${NAMES[cardColor(card)]} ${cardValue(card) === "H" ? "투자" : cardValue(card)}`;

/** The same position with the mover in seat zero, at the bottom of the board. */
function fromMover(s: GameState): GameState {
  if (s.toMove === 0) return s;
  const flip = <T,>([a, b]: T[]) => [b, a];
  return {
    ...s, toMove: 0, cardLoc: s.cardLoc.map(l => [0, 2, 1, 4, 3, 5][l]),
    colTop: flip(s.colTop), colHandshakes: flip(s.colHandshakes), colLength: flip(s.colLength),
  };
}

function load(view: View): GameState {
  const deal = view.seed ? matchFromSeed(view.seed) : { deckOrders: view.orders!, coinFlips: view.coins! };
  let match = matchFromOrders(deal.deckOrders, deal.coinFlips, view.rounds);
  for (const action of view.actions) {
    if (match.roundComplete) match = matchAdvanceRound(match);
    if (!matchLegalActionMask(match)[action]) throw new Error(`Illegal move ${action}`);
    match = matchStep(match, action);
  }
  return fromMover((match.roundComplete ? matchAdvanceRound(match) : match).round);
}

function Position({ view }: { view: View }) {
  const state = load(view);
  const deck = N_CARDS - state.drawPtr;
  const hand = currentHandSorted(state, 0);
  const legal = legalActionMask(state);
  const lead = (s: GameState) => boardScore(s)[0] - boardScore(s)[1];
  const gains = hand.map((_, slot) => PLACES.map(place =>
    legal[encodeAction(slot, place, 0)] ? lead(previewPlacement(state, slot, place)) - lead(state) : null));
  // Only the last card of the deck makes the gain of a move its final value.
  const best = deck === 1 ? Math.max(...gains.flat().filter(g => g !== null)) : null;
  return <section className="position">
    <h2>{view.title}</h2>
    <p>덱 {deck}장 남음 · 내 차례 · 위는 상대, 아래는 나</p>
    <div className="position__board">
      <Board state={state} selectedColor={null} selectedPlace={null} canPlay={false} canDraw={() => false}
        cardRef={() => () => {}} onChoosePlace={() => {}} onCancelPlace={() => {}} onDraw={() => {}} />
    </div>
    <div className="position__hand">
      {hand.map((card, slot) => {
        const [play, discard] = gains[slot];
        return <div key={card}>
          <Card compact card={card} />
          <b className={play !== null && play === best ? "is-best" : ""}>
            {play === null ? "못 냄" : `내면 ${signed(play)}`}
          </b>
          <small className={discard === best ? "is-best" : ""}>버리면 {signed(discard ?? 0)}</small>
        </div>;
      })}
    </div>
    {best !== null && <p className="position__answer">
      정답 {hand.flatMap((card, slot) => [
        ...(gains[slot][0] === best ? [`${label(card)} 내기`] : []),
        ...(gains[slot][1] === best ? [`${label(card)} 버리기`] : []),
      ]).slice(0, 3).join(" 또는 ")} ({signed(best)}점)
    </p>}
    {Object.entries(view.models ?? {}).map(([name, p]) => {
      const [slot, place, mass] = hand.flatMap((_, i) => PLACES.map(k =>
        [i, k, p.slice(encodeAction(i, k, 0), encodeAction(i, k, 0) + 6).reduce((a, b) => a + b, 0)] as const))
        .sort((a, b) => b[2] - a[2])[0];
      const right = best !== null && gains[slot][place] === best;
      return <p key={name} className={best === null ? "" : right ? "is-right" : "is-wrong"}>
        {best === null ? "" : right ? "✓ " : "✗ "}{name}: {label(hand[slot])} {place === PLAY ? "내기" : "버리기"} ({Math.round(mass * 100)}%)
      </p>;
    })}
  </section>;
}

const { title, views } = JSON.parse(new TextDecoder().decode(
  Uint8Array.from(atob(window.location.hash.slice(1)), c => c.charCodeAt(0)))) as { title: string; views: View[] };
createRoot(document.getElementById("root")!).render(<main className="positions">
  <h1>{title}</h1>
  <div>{views.map((view, i) => <Position key={i} view={view} />)}</div>
</main>);
