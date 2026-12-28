// Compile with nvcc -std=c++17 -arch=sm_86 -lcublas.
#define PPO_OPENING_PENALTY
#include "ppo.cuh"

__global__ void check_opening(int *errors) {
  int subset = threadIdx.x & 31, seat = threadIdx.x / 32;
  int color = blockIdx.x, discard = blockIdx.y, wager = blockIdx.z;
  Game g{};
  g.turn = seat;
  g.ptr = 59;
  g.deck[59] = 59;
  g.loc[12 * color + (wager ? 1 : 6)] = 1 + seat;
  for (int j = 0; j < 5; ++j)
    g.cols[(subset & (1 << j)) ? seat : 1 - seat][j] = {0, 1, 1, 0};
  Game plain = g;
  int units = 0, action = discard ? 6 : 0;
  bool over = g.play(action, &units);
  bool original = plain.play(action);
  int n = __popc(subset);
  int expected = discard || (subset & (1 << color)) ? 0 : n * n;
  if (!over || !original || units != (seat ? -expected : expected) ||
      g.margin != plain.margin || g.turn != plain.turn || g.ptr != plain.ptr)
    atomicAdd(errors, 1);
}

int main() {
  if (penalty_scale(500, true) != 1.f || penalty_scale(501, true) != .996f ||
      penalty_scale(625, true) != .5f || penalty_scale(749, true) != .004f ||
      penalty_scale(750, true) != 0.f || penalty_scale(1000, true) != 0.f ||
      penalty_scale(1000, false) != 1.f)
    return 1;
  int *errors;
  CHECK(cudaMallocManaged(&errors, sizeof(int)));
  *errors = 0;
  check_opening<<<dim3(5, 2, 2), 64>>>(errors);
  CHECK(cudaDeviceSynchronize());
  printf("Mismatches across 1280 cases: %d\n", *errors);
  return *errors ? 2 : 0;
}
