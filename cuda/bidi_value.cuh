#pragma once
#include "bidi.cuh"

namespace bidi {
// Input order is 60 x (7 public, 3 privileged), then 81 global features.
// The first token is the global query; cards 1..60 are its keys and values.
__global__ void pack_value(const BF *src, BF *dst) {
  int i = blockIdx.x;
  for (int j = threadIdx.x; j < 681; j += blockDim.x) {
    int c = j / 10, k = j % 10;
    int from = j >= 600 ? 420 + j - 600
                        : (k < 7 ? 7 * c + k : 501 + 3 * c + k - 7);
    dst[i * CStride + j] = src[i * CStride + from];
  }
}

struct Value {
  static_assert(depth == 1 && fused && pre && !final_norm);
  static constexpr int width = value_width;
  static constexpr int capacity = 2 * M;
  static constexpr int start = bidi_weights, block = start + 681 * width;
  static constexpr int head = block + value_depth * value_slab, pitch = width * 64;
  static_assert(head + width == model_weights);
  Encoder<capacity, width, value_depth, false> core;
  BF *input[1] = {alloc<BF>(capacity * CStride)};
  BF *packed = alloc<BF>(capacity * CStride);
  BF *dy = alloc<BF>(capacity);
  float *output = alloc<float>(capacity), *output_grad = alloc<float>(capacity);

  Value(cublasHandle_t h, Optimizer &opt, std::mt19937 &rng) : core(h, opt) {
    // Preserve the MLP critic's downstream shuffle sequence.
    auto local = rng;
    for (int n : {681 * H, H * H, H * H, H}) {
      std::normal_distribution<float> normal;
      for (int i = 0; i < n; i++)
        (void)normal(rng);
    }
    std::vector<float> w(value_weights);
    auto init = [&](int begin, int end, float scale) {
      std::normal_distribution<float> normal(0, scale);
      for (int i = begin; i < end; ++i)
        w[i - start] = normal(local);
    };
    init(start, start + 600 * width, 1.f);
    init(start + 600 * width, block, 1.f / sqrtf(81.f));
    for (int off = block; off < head; off += value_slab) {
      int down = off + value_slab - width * ff;
      init(off, down, 1.f / sqrtf(width));
      init(down, off + value_slab, 1.f / sqrtf(ff));
    }
    init(head, model_weights, .1f / sqrtf(width));
    CHECK(cudaMemcpy(opt.w + start, w.data(), w.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
  }

  // Independent embedding matrix per card, with one batched GEMM for all 60.
  template <bool backward>
  void project(int n, BF *dx = nullptr) {
    float one = 1, zero = 0;
    auto &opt = core.opt;
    for (int global = 0; global <= 1; ++global) {
      int k = global ? 81 : 10, offset = global ? 600 : 0;
      int w = start + offset * width, token = global ? 0 : width;
      void *out = backward ? static_cast<void *>(opt.g + w)
                           : static_cast<void *>(core.x + token);
      CHECK(cublasGemmStridedBatchedEx(
          core.handle, CUBLAS_OP_N, backward ? CUBLAS_OP_T : CUBLAS_OP_N,
          width, backward ? k : n, backward ? n : k, &one,
          backward ? dx + token : opt.bf + w, CUDA_R_16BF,
          backward ? pitch : width, backward ? width : k * width,
          packed + offset, CUDA_R_16BF, CStride, k, &zero, out,
          backward ? CUDA_R_32F : CUDA_R_16BF, backward ? width : pitch,
          backward ? k * width : width, global ? 1 : 60,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  }

  float *forward(int n, BF *saved = nullptr) {
    pack_value<<<n, 256>>>(saved ? saved : input[0], packed);
    project<false>(n);
    BF *x = core.x;
    for (int i = 0; i < value_depth - 1; ++i) {
      auto &layer = core.cache[i];
      core.encode_pre<false>(layer, x, n, block + i * value_slab);
      x = layer.y;
    }
    auto &l = core.cache.back();
    core.encode_pre<true>(l, x, n, head - value_slab);
    // The actor's last-layer kernel returns eight queries. Only row 0
    // contributes to V, so all other cotangents must remain zero.
    float one = 1, zero = 0;
    CHECK(cublasGemmEx(core.handle, CUBLAS_OP_T, CUBLAS_OP_N, 1, n, width,
                       &one, core.opt.bf + head, CUDA_R_16BF, width,
                       l.y, CUDA_R_16BF, 8 * width, &zero, output, CUDA_R_32F,
                       1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return output;
  }

  void backward(int n) {
    auto &l = core.cache.back();
    cast_bf<<<blocks(n), 256>>>(output_grad, dy, n);
    core.mm(width, 1, n, l.y, dy, core.opt.g + head, false, true, 0, 8 * width);
    CHECK(cudaMemsetAsync(core.delta, 0, n * 8 * width * sizeof(BF),
                          cudaStreamPerThread));
    core.mm(width, n, 1, core.opt.bf + head, dy, core.delta,
            false, false, 0, width, 8 * width);
    BF *dx = core.delta, *tmp = core.scratch;
    for (int i = value_depth - 1; i >= 0; --i) {
      int offset = block + i * value_slab;
      if (i == value_depth - 1)
        core.back_pre<true>(core.cache[i], n, offset, dx, tmp);
      else
        core.back_pre<false>(core.cache[i], n, offset, dx, tmp);
      if constexpr (decltype(core)::pre_ff)
        std::swap(dx, tmp);
    }
    project<true>(n, dx);
  }
};
} // namespace bidi
