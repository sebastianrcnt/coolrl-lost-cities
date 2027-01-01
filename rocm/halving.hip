// Playouts for Sequential Halving. hipcc builds the GPU version, g++ -x c++ -fopenmp a CPU one.
#include "halving.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

HD int find(const Entry *e, int n, int64_t job) {  // last entry with first <= job
  int lo = 0;
  while (n > 1) {
    int half = n / 2;
    if (e[lo + half].first <= job) lo += half;
    n -= half;
  }
  return lo;
}

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#ifndef REFILL
#define REFILL 8
#endif
static void check(hipError_t e, const char *what) {
  if (e != hipSuccess) fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)), exit(1);
}
#define CHECK(x) check(x, #x)

// Each lane walks through its own jobs and takes the next one when a round ends. Waiting
// until REFILL lanes of the wave are free keeps the costly deal coherent. Sums are integers
// and random numbers depend only on the job, so scheduling cannot change the result.
__global__ void playouts(const Board *boards, const u64 *stocks, const Entry *entries, int count,
                         int64_t jobs, u64 key, int rule, int horizon, int64_t *sums,
                         int *plies) {
  int64_t job = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  Playout p;
  Random rng(0, 0);
  int entry = 0, total = 0, age = 0;
  bool busy = false;
  while (true) {
    bool want = !busy && job < jobs;
    int wanting = __builtin_popcountll(__ballot(want)), working = __builtin_popcountll(__ballot(busy));
    if (!wanting && !working) break;
    if (want && (wanting >= REFILL || !working)) {
      entry = find(entries, count, job);
      const Entry &e = entries[entry];
      rng = Random(key, u32(job));
      p.start(boards[e.board], stocks[e.board], {e.card, e.discard, e.source}, rng);
      busy = true;
      age = 0;
      job += stride;
    }
    if (busy) {
      if (!p.done()) {
        p.ply(rng, rule);
        total++;
        age++;
      }
      if (p.done() || age >= horizon) {
        atomicAdd((unsigned long long *)&sums[entry], (unsigned long long)p.margin());
        busy = false;
      }
    }
  }
  atomicAdd(plies, total);
}

extern "C" long halving_run(const Board *boards, int n, const Entry *entries, int count,
                            int64_t jobs, u64 key, int rule, int horizon,
                            int64_t *sums) {
  std::vector<u64> stocks(n);
  for (int i = 0; i < n; i++) stocks[i] = boards[i].stock();
  static char *memory = nullptr;
  static size_t room = 0;
  size_t a = n * sizeof(Board), b = n * sizeof(u64), c = count * sizeof(Entry), d = count * 8;
  size_t need = a + b + c + d + 64;
  if (need > room) {
    if (memory) CHECK(hipFree(memory));
    CHECK(hipMalloc((void **)&memory, room = need * 2));
  }
  auto *gb = (Board *)memory;
  auto *gs = (u64 *)(memory + a);
  auto *ge = (Entry *)(memory + a + b);
  auto *gt = (int64_t *)(memory + a + b + c);
  auto *gp = (int *)(memory + a + b + c + d);
  CHECK(hipMemcpy(gb, boards, a, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(gs, stocks.data(), b, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(ge, entries, c, hipMemcpyHostToDevice));
  CHECK(hipMemset(gt, 0, d + sizeof(int)));
  const char *env = getenv("HALVING_BLOCKS");
  int blocks = env ? atoi(env) : 512;
  playouts<<<blocks, 256>>>(gb, gs, ge, count, jobs, key, rule, horizon, gt, gp);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(sums, gt, d, hipMemcpyDeviceToHost));
  int plies;
  CHECK(hipMemcpy(&plies, gp, sizeof plies, hipMemcpyDeviceToHost));
  return (unsigned)plies;
}
#else
extern "C" long halving_run(const Board *boards, int n, const Entry *entries, int count,
                            int64_t jobs, u64 key, int rule, int horizon,
                            int64_t *sums) {
  std::vector<u64> stocks(n);
  for (int i = 0; i < n; i++) stocks[i] = boards[i].stock();
  long plies = 0;
  for (int i = 0; i < count; i++) sums[i] = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : plies) reduction(+ : sums[:count])
  for (int64_t job = 0; job < jobs; job++) {
    int k = find(entries, count, job);
    const Entry &e = entries[k];
    Random rng(key, u32(job));
    Playout p;
    p.start(boards[e.board], stocks[e.board], {e.card, e.discard, e.source}, rng);
    int age = 0;
    for (; !p.done() && age < horizon; age++) p.ply(rng, rule);
    plies += age;
    sums[k] += p.margin();
  }
  return plies;
}
#endif

extern "C" void halving_expert(const Board *boards, int n, int *cards, float *score) {
  for (int i = 0; i < n; i++) {
    Move m = expert_move(boards[i], boards[i].stock(), score + i);
    cards[3 * i] = m.card, cards[3 * i + 1] = m.discard, cards[3 * i + 2] = m.source;
  }
}

// For the tests: the rule's options as card masks, every pile choice, points and one move.
extern "C" void halving_inspect(const Board *boards, int n, const int *cards, u64 *play,
                                u64 *discard, int *sources, int *points, Board *after) {
  for (int i = 0; i < n; i++) {
    const Board &b = boards[i];
    options(b, b.stock(), play[i], discard[i]);
    for (int k = 0; k < 120; k++)
      sources[120 * i + k] = b.hand[b.turn] >> (k / 2) & 1 ? source_after(b, k / 2, k % 2) : -1;
    for (int p = 0; p < 2; p++) points[2 * i + p] = board_points(b.table[p]);
    const int *m = cards + 4 * i;
    after[i] = b;
    apply(after[i], {m[0], m[1], m[2]}, m[3]);
  }
}
