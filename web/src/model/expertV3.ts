import { cardColor, cardRank } from "../game/cards";
import { currentHandSorted, decodeAction, legalActionMask } from "../game/engine";
import { DECK_DRAWS, DRAW_DECK, N_CARDS, N_COLORS, PLAY, type GameState } from "../game/types";

// Integer scores in units of 1/120, matching expert_v3_action in expert.py.
export function expertV3Action(s: GameState): number {
  const me = s.toMove;
  const rival = 1 - me;
  const remaining = N_CARDS - s.drawPtr;
  const hand = currentHandSorted(s);
  const colors = Array.from({ length: N_COLORS }, (_, color) => {
    const top = s.colTop[me][color];
    const opened = s.colLength[me][color] > 0;
    const numbers = hand.filter(card => cardColor(card) === color && cardRank(card) > top);
    const sum = numbers.reduce((total, card) => total + cardRank(card), 0);
    const lowest = numbers.length ? cardRank(numbers[0]) : 11;
    const pile = s.piles[color].at(-1);
    const value = pile === undefined ? 0 : cardRank(pile);
    const draw = value > top && opened && remaining > 1 ? 180 * value + 240 : -3600;
    return { top, opened, sum, lowest, count: numbers.length, draw };
  });

  const needed = colors.reduce((n, c) => n + (c.opened ? c.count : 0), 0);
  const spare = Math.ceil(remaining / 2) - needed;
  const time = Math.min(24, Math.max(0, remaining - 4));
  const placements = hand.map(card => {
    const color = cardColor(card);
    const rank = cardRank(card);
    const wager = rank === 0;
    const { top, opened, sum, lowest, count } = colors[color];
    const playable = rank > top || (wager && top === 0);
    const viable = sum * DECK_DRAWS >= 20 * DECK_DRAWS - 6 * remaining;
    const ready = opened || (viable && count <= spare);
    const invest = sum * DECK_DRAWS >= 20 * DECK_DRAWS - 12 * remaining &&
      spare >= (opened ? 1 : count + 1);
    let play = -500 * 120;
    if (wager && invest) {
      play = 50 * 120;
    } else if (rank === lowest && ready) {
      const urgency = spare <= 0 ? 80 : 0;
      const gap = Math.max(rank - top - 1, 0);
      play = 120 * (27 + (opened ? urgency + 3 * s.colHandshakes[me][color] : -4))
        - 216 * rank - 5 * time * (8 * gap + 2 * rank);
    }
    const rivalTop = s.colTop[rival][color];
    let danger = rank > rivalTop ? rank * (1 + s.colHandshakes[rival][color]) : 0;
    if (wager && rivalTop === 0) danger += 5;
    const keep = wager ? 240 + 30 * sum : 168 * rank + 42 * sum;
    const discard = -480 * danger - (playable ? keep : -600)
      - (opened && playable && !wager ? 60 * 120 : 0);
    return { play, discard };
  });

  let best = -1;
  let highest = -Infinity;
  legalActionMask(s).forEach((valid, action) => {
    if (!valid) return;
    const { handSlot, placeType, drawSource } = decodeAction(action);
    const place = placements[handSlot];
    const draw = drawSource === DRAW_DECK ? 0 : colors[drawSource - 1].draw;
    const score = (placeType === PLAY ? place.play : place.discard) + draw;
    if (score > highest) {
      highest = score;
      best = action;
    }
  });
  if (best < 0) throw new Error("No legal Expert v3 action");
  return best;
}
