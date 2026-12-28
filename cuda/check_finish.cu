// Check terminal decoding against a full simulation of all legal moves.
#include "game.cuh"
#include <cstdio>

__global__ void verify(int *stats) {
  __shared__ Game g;
  __shared__ unsigned char mask[96];
  const int lane = threadIdx.x;
  if (!lane) {
    g.rng.state = (blockIdx.x + 1) * 2654435761u;
    g.carry = 0;
    g.deal();
    g.round = 2;
  }
  __syncwarp();
  while (true) {
    g.legal(mask);
    __syncwarp();
    if (g.ptr == 59)
      break;
    if (!lane) {
      int a = g.rng.next() % 96;
      while (!mask[a])
        a = (a + 1) % 96;
      if (g.best_finish(a, mask) != a)
        atomicAdd(stats, 1);
      g.play(a);
    }
    __syncwarp();
  }
  for (int mode = 0; mode < 3; mode++) {
    if (!lane) {
      g.round = mode == 0 ? 1 : 2;
      if (mode == 2)
        g.steps = 399;
    }
    __syncwarp();
    int best = 0;
    for (int a = lane; a < 96; a += 32) {
      if (!mask[a])
        continue;
      Game copy = g;
      if (copy.play(a)) {
        int gain = (1 - 2 * g.turn) * (copy.margin - g.margin);
        best = max(best, gain);
      }
    }
    best = __reduce_max_sync(0xffffffff, best);
    for (int a = lane; a < 96; a += 32) {
      if (!mask[a])
        continue;
      int z = g.best_finish(a, mask);
      Game b = g, c = g;
      bool terminal = b.play(a) && (g.round == 2);
      if (z < 0 || z >= 96 || !mask[z] || (!terminal && z != a) ||
          (terminal && (!c.play(z) || (1 - 2 * g.turn) * (c.margin - g.margin) != best)))
        atomicAdd(stats, 1);
      atomicAdd(stats + (terminal ? 1 : 2), 1);
    }
    __syncwarp();
  }
}
int main() {
  int *stats;
  if (cudaMallocManaged(&stats, 3 * sizeof(int)) != cudaSuccess)
    return 1;
  stats[0] = stats[1] = stats[2] = 0;
  verify<<<8192,32>>>(stats);
  if (cudaDeviceSynchronize() != cudaSuccess)
    return 2;
  printf("Terminal %d, unchanged %d, mismatches %d\n",stats[1],stats[2],stats[0]);
  return stats[0] || !stats[1] || !stats[2];
}
