/** Browser implementation of lost_cities_jax.expert.expert_action. */
import { cardColor, cardRank, isHandshake } from "../game/cards";
import { boardScore, currentHandSorted, decodeAction, encodeAction, legalActionMask } from "../game/engine";
import {
  DECK_DRAWS, DRAW_DECK, INITIAL_DEAL, LOC_DISCARD, LOC_P0_BOARD, LOC_P0_HAND,
  N_CARDS, N_COLORS, PLAY, type GameState,
} from "../game/types";

export function expertAction(s: GameState, lowestFirst = false): number {
  const me = s.toMove;
  const other = 1 - me;
  const hand = currentHandSorted(s);
  const progress = (s.drawPtr - INITIAL_DEAL) / DECK_DRAWS;
  const active = s.colLength[me].filter(n => n > 0).length;
  const threshold = 12 + progress * 26 + Math.max(active - 2, 0) * 9
    + (active < 3 ? 0 : active < 4 ? 38 : 58);

  // The hidden hand and deck form one pool. Their division and order are private.
  const colors = Array.from({ length: N_COLORS }, (_, color) => {
    const cards = hand.filter(c => cardColor(c) === color);
    const sum = cards.reduce((total, c) => total + cardRank(c), 0);
    const bets = cards.filter(isHandshake).length;
    const high = cards.filter(c => cardRank(c) >= 7).length;
    let unseen = 0;
    s.cardLoc.forEach((loc, c) => {
      if (cardColor(c) !== color || s.handPublic[c] || loc === LOC_DISCARD ||
          loc === LOC_P0_BOARD || loc === LOC_P0_BOARD + 1 || loc === LOC_P0_HAND + me) return;
      unseen += cardRank(c);
    });
    const projected = sum + unseen * ((N_CARDS - s.drawPtr) / DECK_DRAWS) * 0.16;
    const value = (projected - 20) * (1 + bets)
      - Math.max(20 - sum, 0) * (1 + bets * 0.85) + high * 2.5;
    return { value, bets, opened: s.colLength[me][color] > 0,
      canInvest: sum >= 18 && projected > 28 && progress < 0.55 };
  });

  const scores = boardScore(s);
  const tempo = 3 * Math.tanh((scores[me] - scores[other]) / 40);
  const draws = s.piles.map((pile, color) => {
    const card = pile.at(-1);
    if (card === undefined) return -36;
    const rank = cardRank(card);
    const top = s.colTop[me][color];
    const { opened, value } = colors[color];
    const playable = isHandshake(card) ? top === 0 : rank > top;
    const useful = opened || value > 18 || (rank >= 7 && value > -4);
    return playable && useful ? 13 + rank - tempo : -36;
  });

  const placements = hand.map(card => {
    const color = cardColor(card);
    const rank = cardRank(card);
    const bet = isHandshake(card);
    const { value, bets, opened, canInvest } = colors[color];
    const rivalTop = s.colTop[other][color];
    const immediate = bet ? rivalTop === 0 : s.colLength[other][color] > 0 && rank > rivalTop;
    const danger = (immediate ? 24 : rank > rivalTop ? 8 : 0)
      * (1 + 0.8 * s.colHandshakes[other][color]);
    const discard = 20 - rank * 1.05 - (opened ? 16 : 0) - Math.max(value, 0) * 0.42
      - danger - (bet ? 5 : 0);
    let play = -60;
    if (opened) {
      if (!bet) {
        const gap = Math.max(rank - s.colTop[me][color] - 1, 0);
        play = 44 + rank * 2.4 - gap * 8 + Math.max(value, -12) * 0.12;
      } else if (canInvest) {
        play = 22 + Math.max(value, -10) * 0.1 - s.colHandshakes[me][color] * 4 - progress * 10;
      }
    } else {
      const allow = value > threshold || (active < 3 && rank >= 3 && rank <= 6 && value > -4)
        || (active < 4 && rank >= 8 && value > 8);
      const defensive = danger > 22 && active < 3 && rank <= 5 && value > -18;
      if ((allow && (!bet || canInvest)) || defensive) {
        play = bet ? 4 + value * 0.9 + bets - progress * 8 : 18 + value * 1.15 - rank * 0.35;
      }
    }
    return { play: play + 8, discard };
  });

  let best = -1;
  let highest = -Infinity;
  const mask = legalActionMask(s);
  mask.forEach((valid, action) => {
    if (!valid) return;
    const { handSlot, placeType, drawSource } = decodeAction(action);
    const place = placements[handSlot];
    const draw = drawSource === DRAW_DECK ? 4.5 + tempo : draws[drawSource - 1];
    const score = (placeType === PLAY ? place.play : place.discard) + draw - action * 0.0001;
    if (score > highest) {
      best = action;
      highest = score;
    }
  });
  if (best < 0) throw new Error("No legal Expert action");
  if (lowestFirst) {
    const { handSlot, placeType, drawSource } = decodeAction(best);
    const chosen = hand[handSlot];
    if (placeType === PLAY && !isHandshake(chosen)) {
      // Sorted by color and rank. Keep the original expedition and draw source.
      for (let i = 0; i < handSlot; i++) {
        const action = encodeAction(i, PLAY, drawSource);
        if (cardColor(hand[i]) === cardColor(chosen) && !isHandshake(hand[i]) && mask[action]) {
          return action;
        }
      }
    }
  }
  return best;
}
