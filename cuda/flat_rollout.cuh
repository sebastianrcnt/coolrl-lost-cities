#pragma once
// Paired F vs sampled F. Search only at the current move, to round end.
#include "checkpoint.cuh"
#include "sets.cuh"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <numeric>

namespace flat {
#ifndef FLAT_WORLDS
#define FLAT_WORLDS 32
#endif
constexpr int K = 4, W = FLAT_WORLDS, batch = 32, capacity = batch * K * W;
constexpr unsigned key_stride = 1u << 27;  // One range per group of 32 worlds.
static_assert(PPO_SETS == 6 && !sets::mixed);
static_assert(W == 32 || W == 128 || W == 512);
struct Record {
  int decks[3][60], coins[3], moves[1200], total[11], margin, n, ranks[K];
  int agree, fit, held, draws, top_draws, changed_draws;
};
#ifndef FLAT_STOCK
#define FLAT_STOCK 44
#endif
static_assert(FLAT_STOCK >= 1 && FLAT_STOCK <= 44);
struct Root {
  Game g;
  int actions[K];
  bool done;
  __device__ bool search_turn(int seat) const {
    return !done && g.turn == seat && 60 - g.ptr <= FLAT_STOCK;
  }
};

__device__ unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return (x ^ (x >> 16)) | 1u;
}

// Canonicalize all private locations before shuffling. The prefix is only
// needed to keep the observation encoder's deck permutation valid.
__device__ Game sample_world(const Game &r, unsigned seed) {
  Game g = r;
  g.rng.state = seed;
  int n = 0;
  for (int i = 0; i < 60; i++)
    if (!r.loc[i] || (r.loc[i] == 2 - r.turn && !r.pub[i]))
      g.loc[i] = 0;
    else
      g.deck[n++] = i;
  int start = n;
  for (int i = 0; i < 60; i++)
    if (!g.loc[i]) g.deck[n++] = i;
  assert(n == 60 && start <= r.ptr);
  for (int i = 59; i > start; i--) {
    int j = start + g.rng.next() % (i - start + 1);
    int tmp = g.deck[i];
    g.deck[i] = g.deck[j];
    g.deck[j] = tmp;
  }
  for (int i = start; i < r.ptr; i++) g.loc[g.deck[i]] = 2 - r.turn;
  return g;
}

__global__ void init(Root *roots, Record *records, int offset) {
  int i = threadIdx.x;
  Root &r = roots[i];
  r = {};
  r.g.rng.state = mix(offset + i + 81731);
  r.g.deal(records[i].decks[0], records[i].coins[0]);
}

__device__ void advance(Root &r, Record &log, int seat, int a) {
  Game &g = r.g;
  log.moves[log.n++] = a;
  if (!g.play(a)) return;
  for (auto &c : g.cols[seat]) {
    log.total[1] += c.len > 0;
    log.total[3] += c.score() < 0;
    log.total[7] += c.wagers;
    log.total[10] += c.score();
  }
  g.carry += g.margin;
  if (g.round == 2) {
    r.done = true;
    log.margin = (1 - 2 * seat) * g.carry;
  } else {
    ++g.round;
    g.deal(log.decks[g.round], log.coins[g.round]);
  }
}

__global__ void encode(const Root *roots, const Game *sim, const int *ids,
                       Sample *data, BF *input) {
  int i = blockIdx.x, t = threadIdx.x;
  const Game &g = roots ? roots[i].g : sim[ids[i]];
  if (t < 32) g.legal(data[i].mask);
  __shared__ float views[2][681];
  g.observe(views);
  for (int j = t; j < 501; j += 128)
    input[i * AStride + j] = BF(views[g.turn][j]);
}

__device__ int draw(Game &g, const Sample &s, const float *z) {
  int lane = threadIdx.x;
  float lse = log_partition(z, s.mask);
  float u = lane ? 0 : g.rng.uniform();
  u = __shfl_sync(0xffffffff, u, 0);
  int a = -1;
  for (int j = 0; j < 96; j += 32) {
    bool legal = s.mask[j + lane];
    float x = legal ? expf(z[j + lane] - lse) : 0;
    for (int d = 1; d < 32; d *= 2) {
      float prev = __shfl_up_sync(0xffffffff, x, d);
      if (lane >= d) x += prev;
    }
    unsigned hits = __ballot_sync(0xffffffff, legal && x > u);
    if (hits) return j + __ffs(hits) - 1;
    unsigned valid = __ballot_sync(0xffffffff, legal);
    if (valid) a = j + 31 - __clz(valid);
    u -= __shfl_sync(0xffffffff, x, 31);
  }
  return a;
}

__global__ void opponent(Root *roots, Record *logs, Sample *data, float *z) {
  int i = blockIdx.x;
  Root &r = roots[i];
  if (r.done || r.g.turn == (i & 1)) return;
  int a = draw(r.g, data[i], z + 96 * i);
  if (!threadIdx.x) advance(r, logs[i], i & 1, a);
}

__global__ void rank_actions(Root *roots, Sample *data, float *z) {
  int i = threadIdx.x;
  Root &r = roots[i];
  if (r.done || r.g.turn != (i & 1)) return;
  z += 96 * i;
  for (int k = 0; k < K; k++) {
    int best = -1;
    for (int j = 0; j < 96; j++)
      if (data[i].mask[j] && (best < 0 || z[j] > z[best])) best = j;
    assert(best >= 0 && isfinite(z[best]));
    data[i].mask[best] = 0;
    r.actions[k] = best;
  }
}

template<bool static_view = false>
__global__ void branch(Root *roots, Game *sim, int *ids, int *count, int offset) {
  int i = blockIdx.x, w = blockIdx.y * 32 + threadIdx.x;
  const Root &r = roots[i];
  if (!r.search_turn(i & 1)) return;
  // Keep the original 32 keys and add disjoint blocks for larger searches.
  unsigned key = (offset + i) * 1200u + r.g.round * 400 + r.g.steps;
  if constexpr (static_view) key = offset + i;
  unsigned seed = mix(key * 32 + threadIdx.x + blockIdx.y * key_stride);
  Game g = sample_world(r.g, seed);
  if constexpr (static_view) {
    // Static observations only distinguish the pile top. Keep it fixed.
    Random pile_rng{mix(seed ^ 0x71a91551u)};
    for (int c = 0; c < 5; c++)
      for (int a = g.size[c] - 2; a > 0; --a) {
        int b = pile_rng.next() % (a + 1), tmp = g.pile[c][a];
        g.pile[c][a] = g.pile[c][b];
        g.pile[c][b] = tmp;
      }
  }
  if (!w) {
    // Change hidden hand, stock order and RNG, then resample using the same key.
    Game alt = sample_world(r.g, mix(seed ^ 0x918acb31u));
    Game check = sample_world(alt, seed);
    for (int j = 0; j < 60; j++) {
      assert(g.deck[j] == check.deck[j] && g.loc[j] == check.loc[j]);
      if (r.g.pub[j]) assert(g.loc[j] == r.g.loc[j]);
    }
    assert(check.rng.state == g.rng.state);
  }
  for (int k = 0; k < K; k++) {
    int j = (i * K + k) * W + w;
    sim[j] = g;
    if (!sim[j].play(r.actions[k])) ids[atomicAdd(count, 1)] = j;
  }
}

__global__ void rollout(Game *games, int *ids, int *next, int *count,
                        Sample *data, float *z) {
  int i = blockIdx.x, j = ids[i];
  Game &g = games[j];
  int a = draw(g, data[i], z + 96 * i);
  int card = g.warp_hand(a / 12);
  if (!threadIdx.x) {
    assert(a >= 0 && data[i].mask[a] && card == g.hand(a / 12));
    if (!g.play_card(a, card)) next[atomicAdd(count, 1)] = j;
  }
}

__global__ void verify_end(Root *roots, Game *sim) {
  int i = blockIdx.x;
  if (!roots[i].search_turn(i & 1)) return;
  const Game &g = sim[i * K * W + blockIdx.y * 128 + threadIdx.x];
  int delta = 0;
  for (int c = 0; c < 5; c++)
    delta += g.cols[i & 1][c].score() - g.cols[1 - (i & 1)][c].score();
  assert(delta == g.margin * (1 - 2 * (i & 1)));
  assert(g.ptr == 60 || g.steps == 400);
}

__global__ void choose(Root *roots, Record *logs, Game *sim, int *count) {
  int i = threadIdx.x;
  Root &r = roots[i];
  if (r.done) return;
  if (r.g.turn == (i & 1)) {
    int best = 0, high = INT_MIN;
    if (sim && r.search_turn(i & 1)) {
      int half[2][K] = {}, pick[2] = {};
      for (int k = 0; k < K; k++) {
        for (int w = 0; w < W; w++) {
          const Game &g = sim[(i * K + k) * W + w];
          half[w / (W / 2)][k] += g.margin * (1 - 2 * (i & 1));
        }
        for (int h = 0; h < 2; h++)
          if (half[h][k] > half[h][pick[h]]) pick[h] = k;
        int sum = half[0][k] + half[1][k];
        if (sum > high) high = sum, best = k;
      }
      // Diagnostic only. Evaluate the first half's choice on fresh worlds.
      logs[i].agree += pick[0] == pick[1];
      logs[i].fit += half[0][pick[0]] - half[0][0];
      logs[i].held += half[1][pick[0]] - half[1][0];
    }
    logs[i].draws += r.actions[best] % 6 != 0;
    logs[i].top_draws += r.actions[0] % 6 != 0;
    logs[i].changed_draws += r.actions[best] % 6 != r.actions[0] % 6;
    logs[i].ranks[best]++;
    advance(r, logs[i], i & 1, r.actions[best]);
  }
  if (!r.done) atomicAdd(count, 1);
}
} // namespace flat
