#pragma once
#ifndef SETS_BONUS_WEIGHT
#define SETS_BONUS_WEIGHT 1
#endif
// One warp per expedition. The three training-only heads predict length
// (0..12), wager count (0..3), and current score in units of 40 points.
namespace sets {
__global__ void auxiliary_grad(const float *hist, float *pred, int n) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= n) return;
  int lane = threadIdx.x % 32;
  hist += row * local;
  pred += row * 18;
  int wagers = int(hist[1]), length = wagers, points = 0;
  for (int k = 1; k <= 9; ++k) {
    int present = int(hist[k * 7 + 1]);
    length += present;
    points += (k + 1) * present;
  }
  float scale = .1f / n;
  if (length >= 8) scale *= SETS_BONUS_WEIGHT;
  if (lane < 17) {
    int start = lane < 13 ? 0 : 13, end = lane < 13 ? 13 : 17;
    float peak = pred[start], sum = 0;
    for (int i = start + 1; i < end; ++i) peak = fmaxf(peak, pred[i]);
    for (int i = start; i < end; ++i) sum += expf(pred[i] - peak);
    float prob = expf(pred[lane] - peak) / sum;
    int target = lane < 13 ? length : 13 + wagers;
    __syncwarp(0x1ffff);
    pred[lane] = scale * (prob - (lane == target));
  } else if (lane == 17) {
    int score = length ? (points - 20) * (1 + wagers) + 20 * (length >= 8) : 0;
    pred[17] = scale * (pred[17] - score / 40.f);
  }
}
} // namespace sets
