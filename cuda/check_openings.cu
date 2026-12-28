// Compare the capped CUDA mask with the ordinary one on every subset of
// opened colors. Include wager-only openings, both seats and all draw sources.
#include "game.cuh"
#include <cstdio>

__global__ void verify(int *errors) {
  __shared__ Game game;
  __shared__ unsigned char base[96], limited[96];
  int lane = threadIdx.x, subset = blockIdx.x & 31, player = blockIdx.x / 32;
  int cap = blockIdx.y + 1;
  if (!lane) {
    game.turn = player;
    for (int c = 0; c < 5; ++c) {
      game.cols[player][c] = {};
      game.cols[1 - player][c] = {};
      // Every opened column contains just a wager, so its top rank is zero.
      if (subset & (1 << c))
        game.cols[player][c] = {0, 1, 1, 0};
      else
        game.cols[1 - player][c] = {0, 1, 1, 0};
      game.size[c] = 1;
      for (int j = 0; j < 12; ++j)
        game.loc[c * 12 + j] = 0;
      game.loc[c * 12 + 1] = 1 + player;
      if (c < 3)
        game.loc[c * 12 + 6] = 1 + player;
    }
  }
  __syncwarp();
  game.legal(base);
  game.legal(limited, nullptr, nullptr, cap);
  __syncwarp();
  for (int a = lane; a < 96; a += 32) {
    int color = game.hand(a / 12) / 12;
    bool blocked = a % 12 < 6 && __popc(subset) >= cap && !(subset & (1 << color));
    bool valid = a % 12 < 6 || a % 6 != color + 1;
    if (base[a] != valid || limited[a] != (valid && !blocked))
      atomicAdd(errors, 1);
  }
}

int main() {
  int *errors;
  if (cudaMallocManaged(&errors, sizeof(int)) != cudaSuccess)
    return 1;
  *errors = 0;
  verify<<<dim3(64, 5), 32>>>(errors);
  if (cudaDeviceSynchronize() != cudaSuccess)
    return 2;
  printf("Mismatches across 30,720 action flags: %d\n", *errors);
  return *errors ? 3 : 0;
}
