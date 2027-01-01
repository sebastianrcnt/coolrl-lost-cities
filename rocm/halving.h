// Bit-packed rounds and the "strict" playout of src/lost_cities_jax/halving.py.
// Plain C++ as well, so the rules can be compared with the JAX engine on a CPU.
#pragma once
#include <cstdint>

#if defined(__HIP__) || defined(__HIPCC__)
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 Color = 0xfff, Wagers = 7, Numbers = 0xff8;  // slots of one color
constexpr u64 Deck60 = (u64(1) << 60) - 1;
constexpr int MaxSteps = 400;

HD int popc(u32 x) { return __builtin_popcount(x); }
HD int popcl(u64 x) { return __builtin_popcountll(x); }
HD int lowest(u64 x) { return __builtin_ctzll(x); }
HD u32 part(u64 cards, int c) { return u32(cards >> (12 * c)) & Color; }
HD int rank_of(int slot) { return slot < 3 ? 0 : slot - 1; }
// Ranks 2..10 sit in bits 3..11. Add them by binary digit.
HD int rank_sum(u32 m) {
  return popc(m & 0x550) + 2 * popc(m & 0x998) + 4 * popc(m & 0x1e0) + 8 * popc(m & 0xe00);
}
HD int top_rank(u32 m) { return m & Numbers ? 30 - __builtin_clz(m) : 0; }
// Cards of a color that may still go on its expedition.
HD u32 open_slots(u32 m) {
  return m & Numbers ? Color & ~((u32(2) << (31 - __builtin_clz(m))) - 1) : Color;
}
HD int nth(u64 m, int n) {  // position of the n-th set bit, n from 0
  int at = 0;
  for (int w = 32; w; w /= 2) {
    int k = popcl(m & (((u64(1) << w) - 1) << at));
    if (n >= k) n -= k, at += w;
  }
  return at;
}

struct Random {  // sfc32
  u32 a, b, c, d;
  HD Random(u64 key, u32 job) : a(u32(key)), b(u32(key >> 32)), c(job), d(1) {
    for (int i = 0; i < 12; i++) next();
  }
  HD u32 next() {
    u32 t = a + b + d++;
    a = b ^ (b >> 9);
    b = c + (c << 3);
    c = ((c << 21) | (c >> 11)) + t;
    return t;
  }
  HD int below(u32 n) { return int((u64(next()) * n) >> 32); }
};

struct Board {
  u64 hand[2], table[2], known;  // known: hand cards taken from a pile
  u64 pile[5];                   // four bits per card, top card lowest
  int32_t size[5];
  int32_t turn, drawn, steps;    // drawn: cards dealt or taken from the stock

  HD u64 stock() const {
    u64 out = hand[0] | hand[1] | table[0] | table[1];
    for (int c = 0; c < 5; c++)
      for (int i = 0; i < size[c]; i++) out |= u64(1) << (12 * c + int(pile[c] >> (4 * i) & 15));
    return Deck60 & ~out;
  }
};

HD int board_points(u64 table) {
  int total = 0;
  for (int c = 0; c < 5; c++) {
    u32 m = part(table, c);
    if (m) total += (rank_sum(m) - 20) * (1 + popc(m & Wagers)) + 20 * (popc(m) >= 8);
  }
  return total;
}

struct Move {
  int card, discard, source;  // source 0 is the stock, 1..5 are the piles
};

// The stock card is passed in, which lets tests replay the JAX deck order.
HD void apply(Board &b, Move m, int stock_card) {
  int me = b.turn, c = m.card / 12;
  u64 bit = u64(1) << m.card;
  b.hand[me] &= ~bit;
  b.known &= ~bit;
  if (m.discard) {
    b.pile[c] = b.pile[c] << 4 | u64(m.card % 12);
    b.size[c]++;
  } else {
    b.table[me] |= bit;
  }
  if (m.source) {
    int s = m.source - 1;
    u64 got = u64(1) << (12 * s + int(b.pile[s] & 15));
    b.pile[s] >>= 4;
    b.size[s]--;
    b.hand[me] |= got;
    b.known |= got;
  } else {
    b.hand[me] |= u64(1) << stock_card;
    b.drawn++;
  }
  b.turn = 1 - me;
  b.steps++;
}

// Cards of one unopened color in hand that may open it. Later cards only lower both sums.
HD u32 promising(u32 held, u32 unseen, u32 gone, int stock, int hidden) {
  u32 best = Numbers & ~gone, ok = 0;
  for (int extra = popc(best) - (stock + 1) / 2; extra > 0; extra--) best &= best - 1;
  for (u32 left = held; left; left &= left - 1) {
    u32 from = ~((left & -left) - 1);
    if (left & Wagers) from = ~u32(0);
    if (rank_sum(best & from) <= 20) break;
    // mine + stock / 2 / hidden * unseen > 20, without rounding
    if (2 * hidden * rank_sum(held & from) + stock * rank_sum(unseen & from) <= 40 * hidden) break;
    ok |= left & -left;
  }
  return ok;
}

// Cards the strict rule allows to play and to discard.
HD void options(const Board &b, u64 stock_cards, u64 &play, u64 &discard) {
  int me = b.turn, stock = 60 - b.drawn;
  u64 hand = b.hand[me], unseen = stock_cards | (b.hand[1 - me] & ~b.known);
  int hidden = popcl(unseen);
  play = 0;
  u64 keep = 0;
  for (int c = 0; c < 5; c++) {
    u32 held = part(hand, c);
    if (!held) continue;
    u32 mine = part(b.table[me], c), theirs = part(b.table[1 - me], c), go;
    if (mine) {
      u32 can = held & open_slots(mine), numbers = can & Numbers;
      go = (can & Wagers) | (numbers & -numbers);
      keep |= u64(can) << (12 * c);
    } else {
      go = promising(held, part(unseen, c), mine | theirs, stock, hidden);
    }
    if (theirs) keep |= u64(held & open_slots(theirs)) << (12 * c);
    play |= u64(go) << (12 * c);
  }
  discard = hand & ~keep;
  if (!play && !discard) discard = hand;
}

// The best pile card for an own expedition, or the stock.
HD int source_after(const Board &b, int card, int discard) {
  int best = 0, rank = -1, c0 = card / 12;
  for (int c = 0; c < 5; c++) {
    u32 mine = part(b.table[b.turn], c);
    if (c == c0) {
      if (discard) continue;
      mine |= u32(1) << (card % 12);
    }
    if (!b.size[c] || !mine) continue;
    int top = int(b.pile[c] & 15);
    if ((open_slots(mine) >> top & 1) && rank_of(top) > rank) best = c + 1, rank = rank_of(top);
  }
  return best;
}

HD Move strict_move(const Board &b, u64 stock_cards, Random &rng) {
  u64 play, discard;
  options(b, stock_cards, play, discard);
  int n = popcl(play), k = rng.below(n + popcl(discard));
  int away = k >= n, card = away ? nth(discard, k - n) : nth(play, k);
  return {card, away, source_after(b, card, away)};
}

struct Playout {
  Board b;
  u64 stock_cards;
  int seat;

  HD void move(Move m, Random &rng) {
    int card = -1;
    if (!m.source) {
      card = nth(stock_cards, rng.below(popcl(stock_cards)));
      stock_cards &= ~(u64(1) << card);
    }
    apply(b, m, card);
  }
  // Deal what the mover cannot see again, then make the candidate move.
  HD void start(const Board &root, u64 root_stock, Move first, Random &rng) {
    b = root;
    seat = root.turn;
    u64 &rival = b.hand[1 - seat], secret = rival & ~b.known;
    stock_cards = root_stock | secret;
    rival &= b.known;
    for (int n = popcl(secret); n > 0; n--) {
      u64 bit = u64(1) << nth(stock_cards, rng.below(popcl(stock_cards)));
      rival |= bit;
      stock_cards &= ~bit;
    }
    move(first, rng);
  }
  HD bool done() const { return b.drawn >= 60 || b.steps >= MaxSteps; }
  HD void ply(Random &rng) { move(strict_move(b, stock_cards, rng), rng); }
  HD int margin() const { return board_points(b.table[seat]) - board_points(b.table[1 - seat]); }
};

// One candidate of one board and the index of its first playout.
struct Entry {
  int32_t board, card, discard, source;
  int64_t first;
};
