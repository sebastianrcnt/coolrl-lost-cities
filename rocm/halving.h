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

HD float clip(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

// The greedy move of _scores in src/lost_cities_jax/expert_v5.py, in the same order of
// float operations. Ties go to the first action, as with argmax.
HD Move expert_move(const Board &b, u64 stock_cards, float *best_score = nullptr) {
  const int me = b.turn, remaining = 60 - b.drawn, turns = (remaining + 1) / 2;
  const float early = clip((remaining - 2) / 35.0f, 0, 1);
  const float frac = remaining / (remaining + 8.0f);
  const u64 hand = b.hand[me], unseen = stock_cards | (b.hand[1 - me] & ~b.known);
  struct {
    int top, length, bets, rival_top, rival_length, rival_bets, sums, count, held_bets, low;
    u32 valid, unknown;
    float prospect, investment;
  } s[5];
  int reserved = 0;
  for (int c = 0; c < 5; c++) {
    u32 held = part(hand, c), mine = part(b.table[me], c), theirs = part(b.table[1 - me], c);
    auto &x = s[c];
    x.top = top_rank(mine), x.length = popc(mine), x.bets = popc(mine & Wagers);
    x.rival_top = top_rank(theirs), x.rival_length = popc(theirs);
    x.rival_bets = popc(theirs & Wagers);
    x.valid = held & open_slots(mine);
    u32 numbers = x.valid & Numbers;
    x.sums = rank_sum(numbers), x.count = popc(numbers), x.held_bets = popc(x.valid & Wagers);
    x.low = numbers ? __builtin_ctz(numbers) - 1 : 11;
    x.unknown = part(unseen, c) & Numbers;
    reserved += x.length ? x.count : 0;
    int cards = popc(x.valid), big = popc(x.valid & 0xe00), rich = cards + x.length - 4;
    float ev = x.sums + rank_sum(x.unknown) * 0.39f * frac;
    float strong = big * -0.18f + 0.66f * (cards > 3 ? cards - 3 : 0);
    x.prospect = ev + 3.67f * early - 24.52f;
    int all_bets = x.bets + popc(held & Wagers);
    float quality = -0.93f * (x.count - 2) + 0.61f * (all_bets - 1) -
                    1.03f * (rich > 0 ? rich : 0) + 0.25f * (big - 1);
    quality += 1.28f * (x.bets > 1 ? x.bets - 1 : 0);
    quality -= 4.75f * (x.count < 2 ? 2 - x.count : 0);
    quality -= 0.57f * (x.rival_top == 0);
    x.investment = ev - 26.32f + 6.95f * early + strong + quality;
  }
  const int spare = turns - reserved;
  const float patience = clip((spare + 0.5f) * 0.33f, 0, 1) * clip((remaining - 2) / 10.0f, 0, 1);
  float draw[5];
  int pile_rank[5];
  for (int c = 0; c < 5; c++) {
    auto &x = s[c];
    draw[c] = -1e6f, pile_rank[c] = 0;
    if (!b.size[c]) continue;
    int r = pile_rank[c] = rank_of(int(b.pile[c] & 15));
    bool opened = x.length > 0;
    bool ok = r > x.top && (opened || (x.prospect + r >= 0 && x.count >= 1));
    float worth = r * (1 + 1.5f * x.bets) + 20.44f * (x.length + x.count >= 7) + 2.14f * opened;
    float d = ok ? worth - 5.35f - 2.73f * early : -100.0f;
    if (r == 0 && x.top == 0 && x.sums > 0)
      d = x.investment - 2.9f - 1.78f * early + 2.08f * x.bets - 1.11f * x.count;
    d += 5.63f * (spare <= 0);
    d -= 0.98f * (x.top == 0 && r > 0);
    d += 4.81f * (x.length + x.count >= 6 && r > x.top);
    d -= 0.14f * (x.rival_bets > 0 && r > x.rival_top);
    d -= 3.67f * (spare < 0 ? -spare : 0);
    if (remaining <= 4) d = spare < 0 ? 3.19f : -80.0f;
    draw[c] = d;
  }
  Move best{0, 0, 0};
  float top_score = -1e30f;
  for (u64 left = hand; left; left &= left - 1) {
    int card = lowest(left), c = card / 12, slot = card % 12, rank = rank_of(slot);
    auto &x = s[c];
    bool wager = slot < 3, valid = x.valid >> slot & 1, opened = x.length > 0;
    bool fits_rival = rank > x.rival_top;
    float danger = fits_rival ? rank * (1 + 0.51f * x.rival_bets)
                   : wager && x.rival_top == 0 ? 6.87f
                                               : 0.0f;
    danger += 2.46f * (x.rival_length >= 5 && fits_rival);
    danger *= x.rival_length > 0 ? 1.0f : 0.84f;
    float play = -1000.0f, discard;
    if (valid) {
      if (remaining <= 2) {
        // Immediate points, including the cost of opening and the bonus.
        u32 mine = part(b.table[me], c);
        u64 was = u64(mine) << (12 * c), now = was | u64(1) << card;
        play = board_points(now) - board_points(was);
      } else if (wager) {
        if (x.count < turns && x.sums > 0) play = -2.51f + 4.47f * x.investment + 6.18f * x.bets;
      } else if (rank == x.low && (opened || x.count <= turns)) {
        int missed = rank_sum(x.unknown & open_slots(part(b.table[me], c)) & ((1u << slot) - 1));
        float v = 10.85f - 0.99f * x.bets + 20.44f * (x.length == 7);
        v -= patience * (-1.33f * rank + 2.09f * missed * (1 + 0.4f * x.bets));
        v -= patience * (7.42f * (rank >= 8) - 5.74f * (rank >= 6));
        v += 2.03f * (1 - patience) * rank * (1 + x.bets);
        v += 10.79f * (x.top == 0 && x.bets == 0) * early;
        v += 3.72f * (x.top == 0 && x.bets > 0) * early;
        v -= 2.38f * (x.top == 0 && x.held_bets > 0) * early;
        v -= 13.47f * (x.top == 0) * early;
        if (!opened) v = v + 4.47f * (x.prospect < 2 ? x.prospect : 2.0f) - 16.58f;
        v += 1.94f * clip((remaining - 6) / 18.0f, 0, 1) * (rank >= 8);
        play = v;
      }
    }
    if (remaining <= 2) {
      discard = -0.001f * danger;
    } else {
      float keep = wager ? 8.05f + 0.87f * x.investment : 1.32f * rank + 0.87f * x.prospect;
      discard = (valid ? -(keep > -5 ? keep : -5.0f) - 70 * (opened && !wager) : -1.11f) -
                4.89f * danger;
      discard -= 1.17f * (valid && wager) * early;
      discard += 3.27f * (valid && rank <= 4 && !wager && x.bets == 0);
      discard += -2.5f * (!opened && !wager) + 3.16f * (!valid && wager);
      discard -= 6.12f * (rank >= 7) - 0.44f * (valid && !opened) * x.sums -
                 1.49f * x.bets * valid;
      discard += 4.34f * clip((remaining - 5) / 15.0f, 0, 1);
    }
    for (int away = valid ? 0 : 1; away < 2; away++) {
      float base = away ? discard : play;
      if (base > top_score) top_score = base, best = {card, away, 0};
      for (int k = 0; k < 5; k++) {
        if (!b.size[k] || (away && k == c)) continue;
        float v = base + draw[k];
        if (!away && k == c && !wager && rank >= pile_rank[k]) v += -50;
        if (v > top_score) top_score = v, best = {card, away, k + 1};
      }
    }
  }
  if (best_score) *best_score = top_score;
  return best;
}

enum Rule { Strict, Expert };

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
  HD void ply(Random &rng, int rule) {
    move(rule == Expert ? expert_move(b, stock_cards) : strict_move(b, stock_cards, rng), rng);
  }
  HD int margin() const { return board_points(b.table[seat]) - board_points(b.table[1 - seat]); }
};

// One candidate of one board and the index of its first playout.
struct Entry {
  int32_t board, card, discard, source;
  int64_t first;
};
