import { Card } from "./Card";
import {
  COLOR_GLYPHS,
  COLOR_HEX,
  EXPEDITION_NAMES,
  cardRank,
  isHandshake,
} from "../game/cards";
import { cardsOnBoard } from "../game/engine";
import { DISCARD, PLAY, type GameState, type PlaceType } from "../game/types";

interface BoardProps {
  state: GameState;
  selectedColor: number | null;
  selectedPlace: PlaceType | null;
  canPlay: boolean;
  canDraw: (source: number) => boolean;
  onChoosePlace: (place: PlaceType) => void;
  onDraw: (source: number) => void;
}

function expeditionScore(cards: number[]): string | null {
  if (!cards.length) return null;
  const handshakes = cards.filter(isHandshake).length;
  const ranks = cards.reduce((sum, card) => sum + cardRank(card), 0);
  const score = (ranks - 20) * (1 + handshakes) + (cards.length >= 8 ? 20 : 0);
  return `${score >= 0 ? "+" : ""}${score}${handshakes ? ` ×${handshakes + 1}` : ""}`;
}

export function Board({
  state,
  selectedColor,
  selectedPlace,
  canPlay,
  canDraw,
  onChoosePlace,
  onDraw,
}: BoardProps) {
  return (
    <section className="board" aria-label="Expeditions and discard piles">
      {EXPEDITION_NAMES.map((name, color) => {
        const opponent = cardsOnBoard(state, 1, color);
        const mine = cardsOnBoard(state, 0, color);
        const discard = state.piles[color];
        const playTarget = selectedColor === color && selectedPlace === null && canPlay;
        const discardTarget = selectedColor === color && selectedPlace === null;
        const drawTarget = selectedPlace !== null && canDraw(color + 1);
        return (
          <article
            className="lane"
            key={name}
            style={{ "--lane-color": COLOR_HEX[color] } as React.CSSProperties}
          >
            <div className="lane__zone lane__zone--opponent">
              {opponent.length ? (
                <div className="card-stack card-stack--opponent">
                  {opponent.map((card) => <Card compact card={card} key={card} />)}
                </div>
              ) : (
                <span className="lane__ghost">{COLOR_GLYPHS[color]}</span>
              )}
              {expeditionScore(opponent) && <b className="score-chip">{expeditionScore(opponent)}</b>}
            </div>

            <button
              type="button"
              className={`lane__discard ${discardTarget ? "is-target" : ""} ${drawTarget ? "is-draw-target" : ""} ${selectedPlace === DISCARD && selectedColor === color ? "is-chosen" : ""}`}
              onClick={() => drawTarget ? onDraw(color + 1) : discardTarget ? onChoosePlace(DISCARD) : undefined}
              disabled={!discardTarget && !drawTarget}
              aria-label={`${name} discard pile`}
            >
              {discard.length ? <Card compact card={discard.at(-1)!} /> : <span className="lane__ghost">{COLOR_GLYPHS[color]}</span>}
              {discard.length > 1 && <b className="pile-count">×{discard.length}</b>}
            </button>
            <span className="lane__name">{name}</span>

            <button
              type="button"
              className={`lane__zone lane__zone--mine ${playTarget ? "is-target" : ""} ${selectedPlace === PLAY && selectedColor === color ? "is-chosen" : ""}`}
              onClick={() => playTarget ? onChoosePlace(PLAY) : undefined}
              disabled={!playTarget}
              aria-label={`Your ${name} expedition`}
            >
              {mine.length ? (
                <div className="card-stack card-stack--mine">
                  {mine.map((card) => <Card compact card={card} key={card} />)}
                </div>
              ) : (
                <span className="lane__ghost">{COLOR_GLYPHS[color]}</span>
              )}
              {expeditionScore(mine) && <b className="score-chip">{expeditionScore(mine)}</b>}
            </button>
          </article>
        );
      })}
    </section>
  );
}
