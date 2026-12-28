#pragma once
#include "checkpoint.cuh"

// Stratified starts from ordinary self-play. No actions or returns are replayed.
namespace restarts {
constexpr int regular = 460, per_band = 13, bands = 4, classes = 6;
constexpr int buckets = bands * classes, capacity = 512;
static_assert(B == regular + per_band * bands && Models == 1);

struct Bank {
  int seen[buckets], used[buckets];
  Game states[buckets][capacity];
};

__device__ int bucket(const Game &g) {
  const int left = 60 - g.ptr;
  if (left > 30 || left <= 0)
    return -1;
  int open = 0;
  for (int i = 0; i < 5; ++i)
    open += g.cols[g.turn][i].len > 0;
  return (left > 20 ? 0 : left > 10 ? 1 : left > 5 ? 2 : 3) * classes + open;
}

// Each warp owns one ring. Rotate through the 460 unmodified games.
// Keep one matching state per ring per step, without concurrent writers.
__global__ void collect(const Game *games, Bank *bank, int t) {
  int b = blockIdx.x, lane = threadIdx.x;
  int i = (t * 31 + lane) % regular;
  unsigned hits = __ballot_sync(0xffffffff, bucket(games[i]) == b);
  if (!hits)
    return;
  int source = __shfl_sync(0xffffffff, i, __ffs(hits) - 1);
  int n = lane == 0 ? bank->seen[b]++ : 0;
  int slot = __shfl_sync(0xffffffff, n, 0) % capacity;
  auto *dst = reinterpret_cast<unsigned char *>(&bank->states[b][slot]);
  auto *src = reinterpret_cast<const unsigned char *>(&games[source]);
  for (int j = lane; j < sizeof(Game); j += 32)
    dst[j] = src[j];
}

// Only after a match boundary, so GAE never crosses into the sampled state.
// Keep this environment's live RNG stream for all future decisions and deals.
__global__ void reset(Game *games, const Sample *s, Bank *bank) {
  const int k = blockIdx.x, i = regular + k, lane = threadIdx.x;
  if (!s[i].done)
    return;
  Game &g = games[i];
  int b = 0, slot = 0;
  if (!lane) {
    int options[classes], n = 0;
    for (int c = 0; c < classes; c++) {
      int j = (k / per_band) * classes + c;
      if (bank->seen[j])
        options[n++] = j;
    }
    if (!n)
      b = -1;
    else {
      b = options[g.rng.next() % n];
      slot = g.rng.next() % min(bank->seen[b], capacity);
      atomicAdd(&bank->used[b], 1);
    }
  }
  b = __shfl_sync(0xffffffff, b, 0);
  slot = __shfl_sync(0xffffffff, slot, 0);
  if (b < 0)
    return;
  static_assert(offsetof(Game, rng) == 0);
  auto *dst = reinterpret_cast<unsigned char *>(&g);
  auto *src = reinterpret_cast<const unsigned char *>(&bank->states[b][slot]);
  for (int j = sizeof(Random) + lane; j < sizeof(Game); j += 32)
    dst[j] = src[j];
}

inline void save(const std::string &path, const Bank *bank) {
  std::vector<Bank> h(1);
  CHECK(cudaMemcpy(h.data(), bank, sizeof(Bank), cudaMemcpyDeviceToHost));
  std::ofstream f(path + ".bank", std::ios::binary);
  f.write(reinterpret_cast<const char *>(h.data()), sizeof(Bank));
  f.close();
  checkpoint::check(bool(f), "cannot save restart bank");
  for (int b = 0; b < buckets; ++b)
    fprintf(stderr, "band=%d opened=%d collected=%d starts=%d\n", b / classes,
            b % classes, h[0].seen[b], h[0].used[b]);
}

inline void restore(const std::string &path, Bank *bank) {
  std::vector<Bank> h(1);
  std::ifstream f(path + ".bank", std::ios::binary);
  f.read(reinterpret_cast<char *>(h.data()), sizeof(Bank));
  checkpoint::check(bool(f) && f.peek() == EOF, "invalid restart bank");
  for (int n : h[0].seen)
    checkpoint::check(n >= 0, "negative restart count");
  CHECK(cudaMemcpy(bank, h.data(), sizeof(Bank), cudaMemcpyHostToDevice));
}
} // namespace restarts
