#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include "card_dims.cuh"
struct Random {
  unsigned state;
  __device__ unsigned next() {
    unsigned x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return state = x;
  }
  __device__ float uniform() { return (next() >> 8) * 0x1p-24f; }
};
struct Column {
  int top, wagers, len, sum;
  __device__ int score() const {
    return len ? (sum - 20) * (1 + wagers) + 20 * (len >= 8) : 0;
  }
};
struct Game {
  Random rng;
  int round, carry, turn, ptr, steps, margin;
  int deck[60], loc[60], pub[60], pile[5][12], size[5];
  Column cols[2][5];
  __device__ void deal(const int *order = nullptr, int coin = 0) {
    ptr = 16;
    steps = margin = 0;
    for (int i = 0; i < 60; i++) {
      deck[i] = order ? order[i] : i;
      loc[i] = pub[i] = 0;
    }
    if (!order) {
      for (int i = 59; i > 0; i--) {
        int j = rng.next() % (i + 1), t = deck[i];
        deck[i] = deck[j];
        deck[j] = t;
      }
      coin = rng.next() & 1;
    }
    turn = carry ? int(carry < 0) : coin;
    for (int i = 0; i < 16; i++)
      loc[deck[i]] = 1 + i / 8;
    for (int c = 0; c < 5; c++) {
      size[c] = 0;
      cols[0][c] = cols[1][c] = {};
    }
  }
  __device__ int hand(int slot) const {
    for (int i = 0; i < 60; i++)
      if (loc[i] == 1 + turn && slot-- == 0)
        return i;
    return -1;
  }
  // All lanes in the acting warp ask for the same hand slot.
  __device__ int warp_hand(int slot) const {
    int lane = threadIdx.x;
    unsigned low = __ballot_sync(0xffffffff, loc[lane] == turn + 1);
    unsigned high =
        __ballot_sync(0xffffffff, lane < 28 && loc[lane + 32] == turn + 1);
    bool upper = slot >= __popc(low);
    unsigned bits = upper ? high : low;
    unsigned bit = 1u << lane;
    int rank = (upper ? __popc(low) : 0) + __popc(bits & (bit - 1));
    unsigned selected = __ballot_sync(0xffffffff, (bits & bit) && rank == slot);
    return (upper ? 32 : 0) + __ffs(selected) - 1;
  }
  // Follow the same Fisher-Yates swaps as deal() in reverse to find the
  // initial card at each final position. All permutations stay in registers.
  __device__ void warp_deal() {
    int lane = threadIdx.x;
    Random r{__shfl_sync(0xffffffff, lane == 0 ? rng.state : 0u, 0)};
    unsigned a = 0, b = 0;
#pragma unroll
    for (int k = 59; k >= 0; --k) {
      unsigned draw = r.next();
      if (k == lane)
        a = draw;
      if (k == lane + 32)
        b = draw;
    }
    // Draw k=0 is the starting coin, not a swap.
    int left = a % (lane + 1), right = b % (lane + 33);
    int lo = lane, hi = lane + 32;
#pragma unroll
    for (int k = 1; k < 60; ++k) {
      int j = __shfl_sync(0xffffffff, k < 32 ? left : right, k & 31);
      lo = lo == k ? j : (lo == j ? k : lo);
      if (k >= 32)
        hi = hi == k ? j : (hi == j ? k : hi);
    }
    deck[lane] = lo;
    loc[lo] = lane < 16 ? 1 + lane / 8 : 0;
    pub[lane] = 0;
    if (lane < 28) {
      deck[32 + lane] = hi;
      loc[hi] = 0;
      pub[32 + lane] = 0;
    }
    if (lane < 5) {
      size[lane] = 0;
      cols[0][lane] = cols[1][lane] = {};
    }
    if (!lane) {
      rng = r;
      turn = carry ? int(carry < 0) : int(r.state & 1);
      ptr = 16;
      steps = margin = 0;
    }
  }
  // Public context in the same order as card_features() in card_head.py.
  __device__ void card_context(int id, float *x) const {
    if constexpr (card_dim == 49) {
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        int pos = loc[id / 12 * 12 + j];
        x[j] = j == id % 12;
        x[12 + j] = pos == 1 + turn;
        x[24 + j] = pos == 3 + turn;
        x[36 + j] = pos == 4 - turn;
      }
      x[48] = (60 - ptr) / 44.f;
      return;
    }
    const int c = id / 12, rank = id % 12 < 3 ? 0 : id % 12 - 1;
    const Column &mine = cols[turn][c], &theirs = cols[1 - turn][c];
    int low = 11, sum = 0, count = 0, wagers = 0, opened = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      bool held = loc[12 * c + j] == 1 + turn;
      wagers += held && j < 3;
      if (held && j >= 3 && j - 1 > mine.top) {
        sum += j - 1;
        ++count;
        low = min(low, j - 1);
      }
    }
    for (int j = 0; j < 5; ++j)
      opened += cols[turn][j].len > 0;
    x[0] = mine.len > 0;
    x[1] = rank / 10.f;
    x[2] = id % 12 < 3;
    x[3] = mine.top / 10.f;
    x[4] = mine.wagers / 3.f;
    x[5] = mine.len / 8.f;
    x[6] = mine.sum / 30.f;
    x[7] = sum / 20.f;
    x[8] = count / 4.f;
    x[9] = rank == low;
    x[10] = wagers / 3.f;
    x[11] = theirs.top / 10.f;
    x[12] = theirs.wagers / 3.f;
    x[13] = theirs.len > 0;
    x[14] = (60 - ptr) / 44.f;
    x[15] = opened / 5.f;
  }
  // A warp ranks hand cards by ID, then writes all 96 placement/draw pairs.
  __device__ void legal(unsigned char *mask, float *context = nullptr,
                        unsigned char *ids = nullptr, int opening_limit = 5) const {
    int lane = threadIdx.x % 32;
    // Investment-only expeditions have top == 0 but already count as open.
    bool can_open = true;
    if (opening_limit < 5) {
      unsigned opened = __ballot_sync(0xffffffff, lane < 5 && cols[turn][lane].len > 0);
      can_open = __popc(opened) < opening_limit;
    }
    if constexpr (suit_heads) {
      if (context && lane < 5) {
        float *x = context + hand_dim + lane * 16;
        int n = size[lane];
        card_context(n ? pile[lane][n - 1] : lane * 12, x);
        x[2] = n ? x[2] : 0.f;
        x[9] = cols[1 - turn][lane].len / 8.f;
      }
    }
    unsigned low = __ballot_sync(0xffffffff, loc[lane] == turn + 1);
    unsigned high =
        __ballot_sync(0xffffffff, lane < 28 && loc[lane + 32] == turn + 1);
    for (int i = lane; i < 60; i += 32) {
      unsigned bits = i < 32 ? low : high;
      if (!(bits & (1u << lane)))
        continue;
      int slot = (i < 32 ? 0 : __popc(low)) + __popc(bits & ((1u << lane) - 1));
      if (ids)
        ids[slot] = i;
      if (context)
        card_context(i, context + card_dim * slot);
      if constexpr (suit_heads)
        if (context) context[color_offset + slot] = i / 12;
      int c = i / 12, top = cols[turn][c].top;
      bool playable = i % 12 < 3 ? top == 0 : i % 12 - 1 > top;
      playable &= can_open || cols[turn][c].len > 0;
      for (int d = 0; d < 2; d++)
        for (int j = -1; j < 5; j++)
          mask[12 * slot + d * 6 + j + 1] =
              (d || playable) && (j < 0 || (size[j] && (!d || c != j)));
    }
  }
  // Redirect a match-ending proposal to the best immediate score. A new
  // expedition and an additional wager both lose points on the last move.
  // Ties go to the first numeric play in card-ID order, or slot-zero discard.
  __device__ int best_finish(int proposal, const unsigned char *mask) const {
    if (round != 2 || (steps != 399 && (ptr != 59 || proposal % 6 != 0)))
      return proposal;
    int best = 6, gain = 0, slot = 0;
    for (int i = 0; i < 60; ++i) {
      if (loc[i] != turn + 1)
        continue;
      const auto &col = cols[turn][i / 12];
      int a = 12 * slot++;
      if (!mask[a] || !col.len || i % 12 < 3)
        continue;
      int delta = (i % 12 - 1) * (1 + col.wagers) + 20 * (col.len == 7);
      if (delta > gain) {
        gain = delta;
        best = a;
      }
    }
    return best;
  }
  // Only called with a legal action.
  __device__ bool play(int a, int *opening_units = nullptr) {
    return play_card(a, hand(a / 12), opening_units);
  }
  __device__ bool play_card(int a, int i, int *opening_units = nullptr) {
    int c = i / 12, s = a % 6 - 1;
    pub[i] = 0;
    if (a % 12 >= 6) {
      loc[i] = 5;
      pile[c][size[c]++] = i;
    } else {
      loc[i] = 3 + turn;
      auto &col = cols[turn][c];
      // Optional training signal only. Leave actual scoring and turn order intact.
      if (opening_units && !col.len) {
        int n = 0;
        for (int j = 0; j < 5; ++j)
          n += cols[turn][j].len > 0;
        *opening_units = (1 - 2 * turn) * n * n;
      }
      int before = col.score();
      col.len++;
      if (i % 12 < 3)
        col.wagers++;
      else {
        col.top = i % 12 - 1;
        col.sum += col.top;
      }
      margin += (1 - 2 * turn) * (col.score() - before);
    }
    int draw = s < 0 ? deck[ptr++] : pile[s][--size[s]];
    loc[draw] = 1 + turn;
    pub[draw] = s >= 0;
    turn ^= 1;
    steps++;
    return ptr == 60 || steps == 400;
  }
  __device__ int visible_channel(int i, int p, int l, bool unknown) const {
    int c = i / 12;
    bool top = l == 5 && pile[c][size[c] - 1] == i;
    return l == 1 + p ? 0 : l == 3 + p ? 1 : l == 4 - p ? 2 :
           top ? 3 : l == 5 ? 4 : unknown ? 6 : 5;
  }
  // One block of 128 threads per game, 64 per seat. Shared integer
  // accumulation preserves exact totals regardless of scheduling.
  __device__ void observe(float (&views)[2][681]) const {
    __shared__ int totals[2][31];
    int p = threadIdx.x / 64, i = threadIdx.x % 64, other = 1 - p,
        sign = 1 - 2 * p;
    float *x = views[p];
    if (i < 31)
      totals[p][i] = 0;
    __syncthreads();
    if (i < 60) {
      int l = loc[i], c = i / 12;
      bool hidden = l == 1 + other && !pub[i], unknown = !l || hidden;
      if (hidden)
        atomicAdd(&totals[p][30], 1);
      int ch = visible_channel(i, p, l, unknown);
      for (int j = 0; j < 7; j++)
        x[7 * i + j] = ch == j;
      x[501 + i * 3] = l == 1 + other;
      x[502 + i * 3] = !l;
      x[503 + 3 * deck[i]] = i >= ptr ? (i - ptr) / 60.f : 0.f;
      int rank = i % 12 - 1;
      for (int k = 0; k < 2; k++) {
        int who = p ^ k, kind = l == 1 + who && (!k || pub[i]) ? 0
                                : l == 5                       ? 1
                                : unknown                      ? 2
                                                               : -1;
        if (kind >= 0 && rank >= 2 && rank > cols[who][c].top)
          atomicAdd(&totals[p][15 * k + 3 * c + kind], rank);
      }
    }
    __syncthreads();
    if (i < 30)
      x[471 + i] = totals[p][i] / 54.f;
    if (i < 10) {
      auto col = cols[p ^ (i / 5)][i % 5];
      x[423 + i] = col.top / 10.f;
      x[433 + i] = col.wagers / 3.f;
      x[443 + i] = col.len / 12.f;
    }
    if (i == 0) {
      int h = totals[p][30];
      x[420] = (60 - ptr) / 44.f;
      x[421] = h / 8.f;
      x[422] = steps / 400.f;
      x[453] = sign * margin / 780.f;
      int lead = sign * (margin + carry);
      x[454] = fminf(2, fmaxf(-2, lead / 75.f));
      int bin = (lead >= -60) + (lead >= -30) + (lead >= -12) + (lead >= -1) +
                (lead >= 1) + (lead >= 12) + (lead >= 30) + (lead >= 60);
      for (int j = 0; j < 9; j++)
        x[455 + j] = j == bin;
      for (int j = 0; j < 3; j++)
        x[464 + j] = j == round;
      x[467] = (2 - round) * .5f;
      x[468] = turn == p;
      x[469] = (turn ^ (steps & 1)) == p;
      x[470] = (turn ^ ((59 - ptr) & 1)) == p;
    }
    __syncthreads();
  }
};
