// Compile with -DPPO_PURE. Compare the warp rollout with the serial game over
// legal trajectories, including redeals, public hands and previously banked scores.
#include "ppo.cuh"
#ifndef PPO_PURE
#error Requires PURE_MLP
#endif
__global__ void check_rollout(int *errors) {
  __shared__ Game ref, warp;
  __shared__ float full[2][681];
  __shared__ int4 a[AStride / 8], c[2 * CStride / 8];
  __shared__ __align__(4) unsigned char normal[96], fast[96];
  __shared__ int action, over;
  int t = threadIdx.x;
  if (!t) {
    ref = warp = {};
    ref.rng.state = warp.rng.state = 0x9e3779b9u * (1 + blockIdx.x);
    ref.deal();
  }
  __syncthreads();
  if (t < 32)
    warp.warp_deal();
  __syncthreads();
  for (int i = t; i < AStride / 8; i += 128)
    a[i] = {};
  for (int i = t; i < 2 * CStride / 8; i += 128)
    c[i] = {};
  BF *actor = reinterpret_cast<BF *>(a), *critic = reinterpret_cast<BF *>(c);
  for (int ply = 0; ply < 256; ++ply) {
    for (int j = t; j < sizeof(Game); j += 128)
      if (reinterpret_cast<const unsigned char *>(&ref)[j] !=
          reinterpret_cast<const unsigned char *>(&warp)[j])
        atomicAdd(errors, 1);
    if (t < 32) {
      ref.legal(normal);
      warp.legal(fast);
      for (int j = 0; j < 8; ++j) {
        int id = warp.warp_hand(j);
        if (!t && id != ref.hand(j))
          atomicAdd(errors + 1, 1);
      }
    }
    ref.observe(full);
    observe_pure(warp, actor, critic);
    __syncthreads();
    if (t < 96 && normal[t] != fast[t])
      atomicAdd(errors + 2, 1);
    for (int j = t; j < CStride; j += 128) {
      for (int p = 0; p < 2; ++p) {
        float x = j <= 420 || j == 422 || (464 <= j && j <= 466) ? full[p][j] : 0.f;
        if (j == 454)
          x = fminf(2.f, fmaxf(-2.f, (1 - 2 * p) * ref.carry / 75.f));
        if (__bfloat16_as_ushort(critic[p * CStride + j]) != __bfloat16_as_ushort(BF(x)))
          atomicAdd(errors + 3, 1);
        if (p == ref.turn && j < AStride &&
            __bfloat16_as_ushort(actor[j]) != __bfloat16_as_ushort(BF(x)))
          atomicAdd(errors + 4, 1);
      }
    }
    if (!t) {
      unsigned x = ref.rng.next();
      warp.rng.next();
      action = x % 96;
      while (!normal[action])
        action = (action + 1) % 96;
    }
    __syncthreads();
    if (t < 32) {
      int id = warp.warp_hand(action / 12);
      if (!t) {
        over = ref.play(action);
        if (warp.play_card(action, id) != over)
          atomicAdd(errors + 5, 1);
        if (over) {
          ref.round = (ref.round + 1) % 3;
          ref.carry = ref.round ? ref.carry + ref.margin : 0;
          warp.round = ref.round;
          warp.carry = ref.carry;
          ref.deal();
        }
      }
      __syncwarp();
      if (over)
        warp.warp_deal();
    }
    __syncthreads();
  }
}
int main() {
  int *d = alloc<int>(6), h[6];
  check_rollout<<<256, 128>>>(d);
  CHECK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(d));
  printf("65536 states. Mismatches: game %d, hand %d, legal %d, critic %d, actor %d, end %d\n",
         h[0], h[1], h[2], h[3], h[4], h[5]);
  return h[0] || h[1] || h[2] || h[3] || h[4] || h[5];
}
