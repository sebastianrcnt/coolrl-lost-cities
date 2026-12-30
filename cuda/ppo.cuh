#pragma once
#include "game.cuh"
#include "net.cuh"
#include <cub/device/device_radix_sort.cuh>
constexpr int AStride = (actor_features + 15) / 16 * 16, CStride = 688;
constexpr int B = 512, T = 256, N = B * T, M = N / 32;
struct Sample {
#ifdef PPO_META
  float trace_decay[2];
#endif
#ifdef PPO_CARD_ID
  unsigned char ids[8];
#endif
#ifdef PPO_CARD_INPUT
  BF card_input[128];
#endif
  unsigned char mask[96];
  int action, mover, done;
  float logp, reward, value[2], adv, target[2];
#ifdef PPO_BIDI
  int carry;
#endif
};
#ifdef PPO_META
struct LambdaRule {
  float theta[6], progress;
  int mode;
  __device__ float predict(const Game &g, int p) const {
    float z = theta[0];
    if (mode == 2)
      z += theta[1] * progress;
    if (mode == 3) {
      int opened = 0;
      for (int c = 0; c < 5; ++c)
        opened += g.cols[p][c].len > 0;
      z += theta[1] * ((60 - g.ptr) / 22.f - 1.f) +
           theta[2] * fminf(g.steps / 60.f, 1.f) +
           theta[3] * (g.round - 1) +
           theta[4] * tanhf((1 - 2 * p) * g.carry / 75.f) +
           theta[5] * (opened / 2.5f - 1.f);
    }
    return 1.f / (1.f + expf(-z));
  }
};
__constant__ LambdaRule lambda_rule;
#endif
#ifdef PPO_CARD_ID
// Each hand has eight distinct card IDs. Restrict logits before the existing
// 96-action masked softmax, and apply the transpose to gradients in training.
template <bool backward>
__global__ void card_id_map(const Sample *data, const int *order, float *full,
                            float *slots) {
  int b = blockIdx.x, j = threadIdx.x;
  int row = model_id() * gridDim.x + b;
  const int r = order ? order[model_id() * N + b] : b;
  const int id = data[model_id() * N + r].ids[j / 12];
  auto &dense = full[row * actor_outputs + id * 12 + j % 12];
  auto &compact = slots[row * 96 + j];
  if constexpr (backward)
    dense = compact;
  else
    compact = dense;
}
#endif
#ifdef PPO_BIDI
__device__ BF minimal_input(int j, BF value, int carry, int mover) {
  if (j == 454)
    return BF(fminf(2.f, fmaxf(-2.f, (1 - 2 * mover) * carry / 75.f)));
  return j <= 420 || j == 422 || (464 <= j && j <= 466) ? value : BF(0.f);
}
#endif
#ifdef PPO_PURE
// Only 426 coordinates are observed. Bypass the privileged and aggregate
// feature builder entirely and share the mover's row with the actor.
__device__ void observe_pure(const Game &g, BF *actor, BF *critic) {
  constexpr int Chunks = (467 + 7) / 8;
  __shared__ int4 rows[2][Chunks];
  int p = threadIdx.x / 64, i = threadIdx.x % 64;
  if (i < Chunks)
    rows[p][i] = {};
  __syncthreads();
  auto x = reinterpret_cast<BF *>(rows[p]);
  if (i < 60) {
    int l = g.loc[i];
    bool unknown = !l || (l == 2 - p && !g.pub[i]);
    x[7 * i + g.visible_channel(i, p, l, unknown)] = BF(1.f);
  }
  if (!i) {
    x[420] = BF((60 - g.ptr) / 44.f);
    x[422] = BF(g.steps / 400.f);
    x[454] = BF(fminf(2.f, fmaxf(-2.f, (1 - 2 * p) * g.carry / 75.f)));
    x[464 + g.round] = BF(1.f);
  }
  __syncthreads();
  // The unused suffix is initialized by alloc() and stays zero throughout
  // rollout and gather. Both strides are multiples of eight BF16s.
  if (i < Chunks) {
    int4 v = rows[p][i];
    reinterpret_cast<int4 *>(critic + p * CStride)[i] = v;
    if (actor && p == g.turn)
      reinterpret_cast<int4 *>(actor)[i] = v;
  }
}
#endif
__global__ void init_games(Game *g, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B)
    return;
  g[i].rng.state = seed ^ (0x9e3779b9u * (i + 1));
  if (!g[i].rng.state)
    g[i].rng.state = 1;
  g[i].deal();
}
#ifdef PPO_OPENING_LIMITS
__constant__ int opening_limits[Models];
#endif
__global__ void observe(Game *games, Sample *s, BF *actor, BF *critic,
                        float *context = nullptr) {
  int i = blockIdx.x, t = threadIdx.x;
  games += model_id() * B;
  if (s)
    s += model_id() * N;
  if (actor)
    actor += model_id() * B * AStride;
  critic += model_id() * 2 * (s ? N : B) * CStride;
  Game &g = games[i];
#ifdef PPO_CARD_INPUT
  static_assert(!use_cards && actor_features == 629);
  __shared__ float extra[128];
  if (s && t < 32)
    g.legal(s[i].mask, extra);
  __syncthreads();
  if (s && actor)
    actor[i * AStride + 501 + t] = s[i].card_input[t] = BF(extra[t]);
#elif defined(PPO_CARD_ID)
  if (s && t < 32)
    g.legal(s[i].mask, nullptr, s[i].ids);
#else
  if (s && t < 32) {
#ifdef PPO_OPENING_LIMITS
    g.legal(s[i].mask, nullptr, nullptr, opening_limits[model_id()]);
#else
    g.legal(s[i].mask, use_cards ? context + (model_id() * N + i) * context_dim : nullptr);
#endif
  }
#endif
  if (s && !t)
    s[i].mover = g.turn;
#ifdef PPO_META
  if (s && t < 2)
    s[i].trace_decay[t] = lambda_rule.predict(g, t);
#endif
#ifdef PPO_BIDI
  if (s && !t)
    s[i].carry = g.carry;
#endif
#ifdef PPO_PURE
  observe_pure(g, actor ? actor + i * AStride : nullptr, critic + 2 * i * CStride);
#else
  __shared__ float views[2][681];
  g.observe(views);
  for (int j = t; j < 681; j += 128) {
    for (int p = 0; p < 2; p++) {
      int index = (2 * i + p) * CStride + j;
      BF v = BF(views[p][j]);
      critic[index] = v;
    }
    if (actor && j < 501)
#ifdef PPO_BIDI
      actor[i * AStride + j] = minimal_input(j, BF(views[g.turn][j]), g.carry, g.turn);
#else
      actor[i * AStride + j] = BF(views[g.turn][j]);
#endif
  }
#endif
}
// One warp handles a 96-way distribution (three actions per lane).
__device__ float warp_sum(float x) {
  for (int d = 16; d; d /= 2)
    x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
__device__ float log_partition(const float *z, const unsigned char *mask) {
  int lane = threadIdx.x % 32;
  float peak = -INFINITY;
  for (int j = lane; j < 96; j += 32)
    if (mask[j])
      peak = fmaxf(peak, z[j]);
  for (int d = 16; d; d /= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
  float sum = 0;
  for (int j = lane; j < 96; j += 32)
    if (mask[j])
      sum += expf(z[j] - peak);
  return peak + logf(warp_sum(sum));
}
#ifdef PPO_OPENING_PENALTY
__constant__ float opening_penalty[Models];
inline float penalty_scale(int update, bool fade) {
  if (!fade || update <= 500)
    return 1.f;
  return update >= 750 ? 0.f : (750 - update) / 250.f;
}
#endif
__global__ void act(Game *games, Sample *data, const float *logits) {
  int i = blockIdx.x, lane = threadIdx.x;
  games += model_id() * B;
  Game &g = games[i];
  data += model_id() * N;
  logits += model_id() * B * 96;
  Sample &s = data[i];
  const float *z = logits + 96 * i;
  float lse = log_partition(z, s.mask);
  float u = 0;
  if (!lane)
    u = g.rng.uniform();
  u = __shfl_sync(0xffffffff, u, 0);
  int a = -1;
  for (int j = 0; j < 96; j += 32) {
    bool legal = s.mask[j + lane];
    float x = legal ? expf(z[j + lane] - lse) : 0;
    for (int d = 1; d < 32; d *= 2) {
      float prev = __shfl_up_sync(0xffffffff, x, d);
      if (lane >= d)
        x += prev;
    }
    unsigned hits = __ballot_sync(0xffffffff, legal && x > u);
    if (hits) {
      a = j + __ffs(hits) - 1;
      break;
    }
    unsigned valid = __ballot_sync(0xffffffff, legal);
    if (valid)
      a = j + 31 - __clz(valid);
    u -= __shfl_sync(0xffffffff, x, 31);
  }
  if (!lane) {
    s.action = a;
    s.logp = z[a] - lse;
  }
#ifdef PPO_BEST_FINISH
  // PPO tracks the sampled proposal. The deterministic execution rule does
  // not renormalize the distribution or change the decision to stop.
  if (!lane)
    a = g.best_finish(a, s.mask);
  a = __shfl_sync(0xffffffff, a, 0);
#endif
  int id = g.warp_hand(a / 12);
  int over = 0;
  if (!lane) {
    int prev = g.margin;
#ifdef PPO_OPENING_PENALTY
    int units = 0;
    over = g.play_card(a, id, &units);
    // GAE mirrors player 0's reward for player 1.
    s.reward = (g.margin - prev - opening_penalty[model_id()] * units) / 50.f;
#else
    over = g.play_card(a, id);
    s.reward = (g.margin - prev) / 50.f;
#endif
    s.done = over && g.round == 2;
    if (over) {
      g.carry += g.margin;
      g.round++;
      if (s.done) {
        g.round = 0;
        g.carry = 0;
      }
    }
  }
  if (__shfl_sync(0xffffffff, over, 0)) {
    __syncwarp();
    g.warp_deal();
  }
}
__global__ void store_values(Sample *data, const float *values) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  data += model_id() * N;
  values += model_id() * 2 * M;
  if (i < M) {
    data[i].value[0] = values[2 * i];
    data[i].value[1] = values[2 * i + 1];
  }
}
__constant__ float gae_lambdas[Models];
__global__ void gae(Sample *data, const float *last, float gamma = 1.f) {
  data += model_id() * N;
  last += model_id() * 2 * B;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B)
    return;
  for (int p = 0; p < 2; p++) {
    float v = last[2 * i + p], a = 0;
    for (int t = T - 1; t >= 0; t--) {
      auto &s = data[t * B + i];
#ifdef PPO_META
      const float decay = s.trace_decay[p];
#else
      const float decay = gae_lambdas[model_id()];
#endif
      // One time step is a move by either player. Only match end cuts the trace.
      float next = v + decay * a;
      a = (1 - 2 * p) * s.reward - s.value[p] +
          (s.done ? 0 : gamma * next);
      v = s.value[p];
      s.target[p] = v + a;
      if (s.mover == p)
        s.adv = a;
    }
  }
}
__global__ void normalize(Sample *data, int *matches) {
  data += model_id() * N;
  matches += model_id();
  int t = threadIdx.x;
  float m = 0, v = 0, n = 0;
  for (int j = t; j < N; j += 256) {
    m += data[j].adv;
    n += data[j].done;
  }
  float mean = block_sum(m) / N;
  __syncthreads();
  for (int j = t; j < N; j += 256) {
    float a = data[j].adv - mean;
    v += a * a;
  }
  float inv = rsqrtf(block_sum(v) / N + 1e-8f);
  __syncthreads();
  float completed = block_sum(n);
  if (!t)
    *matches = int(completed);
  for (int j = t; j < N; j += 256)
    data[j].adv = (data[j].adv - mean) * inv;
}
// Sort unique, seed-dependent SplitMix64 keys. Each turn keeps both seats.
using Key = unsigned long long;
__global__ void random_keys(Key *keys, int *indices, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N)
    return;
  Key x = ((Key(seed) << 32) | unsigned(i)) + 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  keys[i] = x ^ (x >> 31);
  indices[i] = i;
}
struct Permutation {
  Key *keys = alloc<Key>(N), *sorted = alloc<Key>(N);
  int *indices = alloc<int>(N), *order = alloc<int>(N * Models);
  void *storage = nullptr;
  size_t bytes = 0;
  Permutation() {
    sort();
    CHECK(cudaMalloc(&storage, bytes));
  }
  void sort(int id = 0) {
    CHECK(cub::DeviceRadixSort::SortPairs(storage, bytes, keys, sorted, indices,
                                          order + id * N, N));
  }
  void shuffle(unsigned seed, int id = 0) {
    random_keys<<<blocks(N), 256>>>(keys, indices, seed);
    sort(id);
  }
};
__global__ void gather(const Sample *data, const BF *views, const int *idx,
                       BF *actor, BF *critic) {
  data += model_id() * N;
  views += model_id() * 2 * N * CStride;
  idx += model_id() * N;
  actor += model_id() * M * AStride;
  critic += model_id() * 2 * M * CStride;
  int b = blockIdx.x, r = idx[b];
  const BF *src = views + 2 * r * CStride;
#ifdef PPO_PURE
  // The last live channel is 466. Both destinations are zero-initialized
  // and all channels beyond it are always zero, including during bootstrap.
  // Share one 16-byte read between the critic and the moving actor.
  static_assert(AStride == 512 && CStride % 8 == 0);
  int seat = threadIdx.x / 64, j = threadIdx.x % 64;
  if (j * 8 < 467) {
    int4 v = reinterpret_cast<const int4 *>(src + seat * CStride)[j];
    reinterpret_cast<int4 *>(critic + (2 * b + seat) * CStride)[j] = v;
    if (data[r].mover == seat)
      reinterpret_cast<int4 *>(actor + b * AStride)[j] = v;
  }
#else
#ifdef PPO_CARD_INPUT
  for (int j = threadIdx.x; j < 128; j += blockDim.x)
    actor[b * AStride + 501 + j] = data[r].card_input[j];
#endif
  // Both strides are multiples of eight BF16 elements.
  for (int j = threadIdx.x; j < 2 * CStride / 8; j += blockDim.x)
    reinterpret_cast<int4 *>(critic + 2 * b * CStride)[j] =
        reinterpret_cast<const int4 *>(src)[j];
  // The first matrix multiply reads the aligned row. Do not expose
  // any of the critic-only features in the actor's padding.
  for (int j = threadIdx.x; j < 501; j += blockDim.x)
#ifdef PPO_BIDI
    actor[b * AStride + j] = minimal_input(j, src[data[r].mover * CStride + j],
                                       data[r].carry, data[r].mover);
#else
    actor[b * AStride + j] = src[data[r].mover * CStride + j];
#endif
#endif
}
__constant__ float entropy_coefs[Models];
__global__ void loss(const Sample *data, const int *idx, const float *logits,
                     const float *values, float *dz, float *dv, float *losses) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  data += model_id() * N;
  idx += model_id() * N;
  logits += model_id() * 96 * M;
  values += model_id() * 2 * M;
  dz += model_id() * 96 * M;
  dv += model_id() * 2 * M;
  losses += model_id() * M;
  const auto &s = data[idx[i]];
  const float *z = logits + 96 * i;
  float lse = log_partition(z, s.mask);
  float ratio = expf(z[s.action] - lse - s.logp);
  float entropy = 0;
  for (int j = lane; j < 96; j += 32)
    if (s.mask[j]) {
      float lp = z[j] - lse;
      entropy -= expf(lp) * lp;
    }
  entropy = warp_sum(entropy);
  const float beta = entropy_coefs[model_id()];
  float coeff = ((s.adv > 0 && ratio > 1.2f) || (s.adv < 0 && ratio < .8f))
                    ? 0
                    : -ratio * s.adv;
  for (int j = lane; j < 96; j += 32) {
    float lp = z[j] - lse, p = s.mask[j] ? expf(lp) : 0;
    dz[96 * i + j] =
        (coeff * ((j == s.action) - p) + beta * p * (lp + entropy)) / M;
  }
  if (lane)
    return;
  float total = -fminf(ratio * s.adv, fminf(1.2f, fmaxf(.8f, ratio)) * s.adv) -
                beta * entropy;
  for (int k = 0; k < 2; k++) {
    float e = values[2 * i + k] - s.target[k];
    dv[2 * i + k] = e / (2 * M);
    total += .25f * e * e;
  }
  losses[i] = total;
}
