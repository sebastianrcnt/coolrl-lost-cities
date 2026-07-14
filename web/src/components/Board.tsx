import { Card } from "./Card";
import { COLOR_HEX, COLOR_NAMES } from "../game/cards";
import { cardsOnBoard } from "../game/engine";
import type { GameState } from "../game/types";

export function Board({ state }: { state: GameState }) {
  return (
    <section className="board" aria-label="Expeditions and discard piles">
      {COLOR_NAMES.map((name, color) => {
        const opponent = cardsOnBoard(state, 1, color);
        const mine = cardsOnBoard(state, 0, color);
        const discard = state.piles[color];
        return (
          <article className="lane" key={name} style={{ "--lane-color": COLOR_HEX[color] } as React.CSSProperties}>
            <header className="lane__header">
              <span className="lane__dot" />
              <span>{name}</span>
            </header>
            <div className="lane__zone lane__zone--opponent">
              {opponent.length ? opponent.map((card) => <Card compact card={card} key={card} />) : <span className="lane__empty">AI</span>}
            </div>
            <div className="lane__discard">
              {discard.length ? <Card compact card={discard.at(-1)!} /> : <span>DISCARD</span>}
              {discard.length > 1 && <b>+{discard.length - 1}</b>}
            </div>
            <div className="lane__zone lane__zone--mine">
              {mine.length ? mine.map((card) => <Card compact card={card} key={card} />) : <span className="lane__empty">YOU</span>}
            </div>
          </article>
        );
      })}
    </section>
  );
}
