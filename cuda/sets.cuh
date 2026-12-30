#pragma once
#include "ppo.cuh"

namespace sets {
// Sum embeddings of (rank, visible location) by multiplying their histogram
// by the embedding table. The three investment cards have the same rank.
constexpr int colors = 5, tokens = 14, width = 64, local = 88, features = 160;
constexpr int decoder = local * width, readout = decoder + features * width;
static_assert(readout + width * 3 == sets_weights);
__device__ int rank(int id) { return max(0, id % 12 - 2); }

__global__ void pack(const BF *obs, float *x, int *ids) {
  int b = blockIdx.x, i = threadIdx.x;
  obs += b * AStride;
  ids += b * tokens;
  if (i < 32) {
    unsigned lo = __ballot_sync(0xffffffff, float(obs[7 * i]) != 0);
    unsigned hi = __ballot_sync(0xffffffff, i < 28 && float(obs[7 * (i + 32)]) != 0);
    unsigned mask = (1u << i) - 1;
    if (lo & (1u << i)) ids[__popc(lo & mask)] = i;
    if (hi & (1u << i)) ids[__popc(lo) + __popc(hi & mask)] = i + 32;
  }
  if (i < 5) {
    int top = -1;
    for (int j = 0; j < 12; ++j)
      if (float(obs[7 * (12 * i + j) + 3])) top = 12 * i + j;
    ids[9 + i] = top;
  }
  if (!i) ids[8] = -1;
  for (; i < colors * local; i += blockDim.x) {
    int c = i / local, k = i % local;
    float v = 0;
    if (k < 7) {
      for (int j = 0; j < 3; ++j) v += float(obs[84 * c + 7 * j + k]);
    } else if (k < 70) v = float(obs[84 * c + 14 + k]);
    else if (k < 76) v = float(obs[423 + (k - 70) * 5 + c]);
    else if (k < 82) v = float(obs[471 + (k - 76) / 3 * 15 + 3 * c + (k - 76) % 3]);
    else v = k == 82;
    x[b * colors * local + i] = v;
  }
}

// Each lane owns one hidden coordinate. The 14 candidates are eight hand
// cards, the stock and five piles. No color or hand index enters the MLP.
template<bool backward>
__global__ void pool(const BF *obs, const int *ids, float *s, float *x) {
  int b = blockIdx.x, i = threadIdx.x;
  s += b * colors * width + i;
  x += b * tokens * features;
  ids += b * tokens;
  obs += b * AStride;
  float h[colors], mean = 0;
#pragma unroll
  for (int c = 0; c < colors; ++c) {
    h[c] = backward ? 0 : fmaxf(0, s[c * width]);
    mean += h[c] * .2f;
  }
  for (int j = 0; j < tokens; ++j, x += features) {
    int id = ids[j], color = j < 8 ? id / 12 : j - 9;
    if constexpr (backward) {
      mean += .2f * x[width + i];
      for (int c = 0; c < colors; ++c)
        if (color == c) h[c] += x[i];
    } else {
      x[i] = color < 0 ? 0.f : fmaxf(0, s[color * width]);
      x[width + i] = mean;
      if (i < 32) {
        float v = i < 10 ? float(id >= 0 && rank(id) == i) :
                  i < 13 ? float(obs[420 + i - 10]) :
                  i < 31 ? float(obs[453 + i - 13]) : 1.f;
        x[128 + i] = v;
      }
    }
  }
  if constexpr (backward)
    for (int c = 0; c < colors; ++c)
      s[c * width] = s[c * width] > 0 ? h[c] + mean : 0;
}

template<bool backward>
__global__ void relu(float *x, const float *h = nullptr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = backward ? (h[i] > 0 ? x[i] : 0) : fmaxf(0, x[i]);
}

template<bool backward>
__global__ void combine(float *scores, float *z) {
  int i = threadIdx.x;
  scores += blockIdx.x * tokens * 3;
  z += blockIdx.x * 96;
  if constexpr (backward) {
    if (i < tokens * 3) {
      float v = 0;
      if (i < 24 && i % 3 < 2)
        for (int d = 0; d < 6; ++d) v += z[(2 * (i / 3) + i % 3) * 6 + d];
      if (i >= 24 && i % 3 == 2)
        for (int a = 0; a < 16; ++a) v += z[a * 6 + i / 3 - 8];
      scores[i] = v;
    }
  } else {
    z[i] = scores[i / 12 * 3 + i / 6 % 2] + scores[(8 + i % 6) * 3 + 2];
  }
}

struct Actor {
  cublasHandle_t handle;
  Optimizer &opt;
  BF *input[1] = {alloc<BF>(M * AStride)};
  float *output = alloc<float>(M * 96), *output_grad = alloc<float>(M * 96);
  int *ids = alloc<int>(M * tokens);
  float *hist = alloc<float>(M * colors * local), *s = alloc<float>(M * colors * width);
  float *x = alloc<float>(M * tokens * features), *dx = alloc<float>(M * tokens * features);
  float *h = alloc<float>(M * tokens * width), *dh = alloc<float>(M * tokens * width);
  float *scores = alloc<float>(M * tokens * 3);

  Actor(cublasHandle_t handle, Optimizer &opt, std::mt19937 &rng) : handle(handle), opt(opt) {
    auto gen = rng;
    std::vector<float> w(sets_weights);
    std::normal_distribution<float> normal;
    for (int i = 0; i < sets_weights; ++i)
      w[i] = normal(gen) * (i < decoder ? .25f : i < readout ? .125f : .05f);
    CHECK(cudaMemcpy(opt.w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    // Preserve the baseline critic initialization and minibatch RNG stream.
    for (int n : {501 * H, H * H, H * H, H * 96}) {
      normal.reset();
      for (int j = 0; j < n; ++j) normal(rng);
    }
  }
  // Row-major FP32 products, including both transposed products for backprop.
  void mm(int m, int n, int k, const float *a, const float *b, float *c,
          bool ta = false, bool tb = false) {
    const float one = 1, zero = 0;
    CHECK(cublasSgemm(handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
        ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &one, b, tb ? k : n,
        a, ta ? m : k, &zero, c, n));
  }
  void forward(int rows) {
    int t = rows * tokens;
    pack<<<rows, 128>>>(input[0], hist, ids);
    mm(rows * colors, width, local, hist, opt.w, s);
    pool<false><<<rows, width>>>(input[0], ids, s, x);
    mm(t, width, features, x, opt.w + decoder, h);
    relu<false><<<blocks(t * width), 256>>>(h);
    mm(t, 3, width, h, opt.w + readout, scores);
    combine<false><<<rows, 96>>>(scores, output);
  }
  void backward(int rows) {
    int t = rows * tokens;
    combine<true><<<rows, 96>>>(scores, output_grad);
    mm(width, 3, t, h, scores, opt.g + readout, true);
    mm(t, width, 3, scores, opt.w + readout, dh, false, true);
    relu<true><<<blocks(t * width), 256>>>(dh, h);
    mm(features, width, t, x, dh, opt.g + decoder, true);
    mm(t, features, width, dh, opt.w + decoder, dx, false, true);
    pool<true><<<rows, width>>>(input[0], ids, s, dx);
    mm(local, width, rows * colors, hist, s, opt.g, true);
  }
};
} // namespace sets
