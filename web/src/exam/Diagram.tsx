// A position in the plain style of the paper's figures. Colors are light tints next to their
// names, so the diagram also reads in black and white.
import { cardColor, cardValue, isHandshake } from "../game/cards";
import { boardScore, cardsOnBoard, currentHandSorted } from "../game/engine";
import type { GameState } from "../game/types";

export const COLORS = ["빨강", "파랑", "초록", "노랑", "보라"];
const short = (card: number) => (isHandshake(card) ? "투" : cardValue(card));

const Chip = ({ card }: { card: number }) => <span className={`chip chip--${cardColor(card)}`}
  aria-label={`${COLORS[cardColor(card)]} ${isHandshake(card) ? "투자" : cardValue(card)}`}>{short(card)}</span>;

/** The score of one color, from the rules of the engine. */
function score(state: GameState, player: 0 | 1, color: number) {
  const cardLoc = state.cardLoc.map((loc, card) => (cardColor(card) === color ? loc : 0));
  return boardScore({ ...state, cardLoc })[player];
}

function Expedition({ state, player, color }: { state: GameState; player: 0 | 1; color: number }) {
  const cards = cardsOnBoard(state, player, color);
  if (!cards.length) return <td className="is-empty">–</td>;
  const points = score(state, player, color);
  return <td><div className="chips">{cards.map(card => <Chip key={card} card={card} />)}</div>
    <small>{points > 0 ? "+" : ""}{String(points).replace("-", "−")}점</small></td>;
}

export function Diagram({ state }: { state: GameState }) {
  return <div className="diagram">
    <table>
      <thead><tr><th /><th>상대 원정</th><th>내 원정</th><th>버린 카드</th></tr></thead>
      <tbody>{COLORS.map((name, color) => {
        const pile = state.piles[color];
        const under = pile.slice(0, -1).sort((a, b) => a - b);
        return <tr key={name}>
          <th>{name}</th>
          <Expedition state={state} player={1} color={color} />
          <Expedition state={state} player={0} color={color} />
          {pile.length ? <td><div className="chips"><Chip card={pile.at(-1)!} />
            {under.length > 0 && <small>아래 {under.map(short).join(" ")}</small>}</div></td>
            : <td className="is-empty">–</td>}
        </tr>;
      })}</tbody>
    </table>
    <div className="diagram__hand"><b>내 손패</b>
      {COLORS.map((name, color) => {
        const cards = currentHandSorted(state, 0).filter(card => cardColor(card) === color);
        return cards.length > 0 && <span className="chips" key={name}><small>{name}</small>
          {cards.map(card => <Chip key={card} card={card} />)}</span>;
      })}
    </div>
  </div>;
}
