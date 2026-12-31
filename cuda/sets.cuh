#pragma once
#include "ppo.cuh"
#include <memory>
#include "sets_aux.cuh"

namespace sets {
// Sum embeddings of (rank, visible location) by multiplying their histogram
// by the embedding table. The three investment cards have the same rank.
__device__ int rank(int id) { return max(0, id % 12 - 2); }

__global__ void pack(const BF *obs, Act *x, int *ids) {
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
// cards, the stock and five piles. Only concat exposes the color order.
template<bool backward>
__global__ void pool(const BF *obs, const int *ids, Act *s, Act *x, Act *global, const Act *aux = nullptr) {
  int b = blockIdx.x, i = threadIdx.x;
  s += b * colors * width + i;
  x += b * tokens * features;
  ids += b * tokens;
  obs += b * AStride;
  // Only the first 16 lanes write the 13 length bins and 3 padding zeros.
  int lengths[colors] = {};
  if constexpr (length_input && !backward) {
    if (i < length_slots) {
#pragma unroll
      for (int c = 0; c < colors; ++c)
        for (int j = 0; j < 12; ++j)
          lengths[c] += int(float(obs[84 * c + 7 * j + 1]));
    }
  }
  float h[colors], values[colors], mean = 0;
#pragma unroll
  for (int c = 0; c < colors; ++c) {
    values[c] = backward && !others ? 0 : fmaxf(0, float(s[c * width]));
    h[c] = backward ? 0 : values[c];
    if constexpr (!others) mean += h[c] * .2f;
  }
  if constexpr (large) mean = backward ? 0.f : float(global[b * width + i]);
  for (int j = 0; j < tokens; ++j, x += features) {
    int id = ids[j], color = j < 8 ? id / 12 : j - 9;
    if constexpr (others) {
      // The stock (color = -1) includes all five. A pile retains its
      // color even when empty. Share max gradients equally across ties.
      float sum = 0, peak = 0;
      int ties = 0;
      for (int c = 0; c < colors; ++c) {
        if (c == color) continue;
        sum += values[c];
        ties = values[c] > peak ? 1 : ties + (values[c] == peak);
        peak = fmaxf(peak, values[c]);
      }
      float scale = color < 0 ? .2f : .25f;
      if constexpr (backward) {
        float avg_grad = float(x[width + i]) * scale;
        float max_grad = float(x[2 * width + i]) / ties;
        for (int c = 0; c < colors; ++c)
          if (c != color) h[c] += avg_grad + (values[c] == peak ? max_grad : 0.f);
      } else {
        x[width + i] = sum * scale;
        x[2 * width + i] = peak;
      }
    }
    if constexpr (backward) {
      if constexpr (concat) {
        for (int c = 0; c < colors; ++c) h[c] += float(x[(1 + c) * width + i]);
      } else if constexpr (!others) mean += (large ? 1.f : .2f) * float(x[width + i]);
      for (int c = 0; c < colors; ++c)
        if (color == c) h[c] += float(x[i]);
    } else {
      x[i] = color < 0 ? 0.f : fmaxf(0, float(s[color * width]));
      if constexpr (concat) {
        for (int c = 0; c < colors; ++c) x[(1 + c) * width + i] = h[c];
      } else if constexpr (!others) x[width + i] = mean;
      if constexpr (length_input) {
        if (i < length_slots)
          x[width + context + 32 + i] = float(color >= 0 && lengths[color] == i);
      }
      if (i < 32) {
        float v = i < 10 ? float(id >= 0 && rank(id) == i) :
                  i < 13 ? float(obs[420 + i - 10]) :
                  i < 31 ? float(obs[453 + i - 13]) : 1.f;
        x[width + context + i] = v;
      }
    }
  }
  if constexpr (backward && large) {
    global[b * width + i] = mean;
    mean = 0.f;
  }
  if constexpr (backward && auxiliary)
    for (int c = 0; c < colors; ++c)
      h[c] += float(aux[(b * colors + c) * width + i]);
  if constexpr (backward)
    for (int c = 0; c < colors; ++c)
      s[c * width] = large ? h[c] : (float(s[c * width]) > 0 ? h[c] + mean : 0);
}

template<bool backward>
__global__ void relu(Act *x, const Act *h = nullptr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = backward ? (float(h[i]) > 0 ? float(x[i]) : 0) : fmaxf(0, float(x[i]));
}

template<bool backward>
__global__ void aggregate(const Act *s, Act *mean, Act *ds = nullptr) {
  int i = blockIdx.x * width + threadIdx.x;
  int j = blockIdx.x * colors * width + threadIdx.x;
  float sum = 0;
  for (int c = 0; c < colors; ++c, j += width) {
    if constexpr (backward)
      ds[j] = float(s[j]) > 0 ? float(ds[j]) + float(mean[i]) * .2f : 0;
    else sum += float(s[j]);
  }
  if constexpr (!backward) mean[i] = sum * .2f;
}

// Three scalar scores and, optionally, one vector per action type.
// The second half of each dot product applies only to matching colors.
constexpr float scale = .3535533905932738f;
__global__ void combine(const float *scores, const int *ids, float *z) {
  int i = threadIdx.x, slot = i / 12, action = i / 6 % 2, draw = i % 6;
  scores += blockIdx.x * tokens * pitch;
  auto p = scores + slot * pitch, d = scores + (8 + draw) * pitch;
  float v = p[action] + d[2];
  if constexpr (pairs) {
    bool same = ids[blockIdx.x * tokens + slot] / 12 == draw - 1;
    float dot = 0;
    for (int k = 0; k < channels; ++k)
      if (k < factors || same)
        dot += p[3 + action * channels + k] * d[3 + 2 * channels + k];
    v += scale * dot;
  }
  z[blockIdx.x * 96 + i] = v;
}

__global__ void uncombine(const float *scores, const int *ids, const float *dz, Act *ds) {
  int b = blockIdx.x;
  scores += b * tokens * pitch;
  ids += b * tokens;
  dz += b * 96;
  for (int i = threadIdx.x; i < tokens * pitch; i += blockDim.x) {
    int token = i / pitch, col = i % pitch;
    int type = col < 3 ? col : (col - 3) / channels, k = (col - 3) % channels;
    float sum = 0;
    if (col >= outputs) {
      ds[b * tokens * pitch + i] = Act(0.f);
      continue;
    }
    if (token < 8 && type < 2) {
      for (int d = 0; d < 6; ++d) {
        float g = dz[(2 * token + type) * 6 + d];
        if (col < 3) sum += g;
        else if (k < factors || ids[token] / 12 == d - 1)
          sum += g * scale * scores[(8 + d) * pitch + 3 + 2 * channels + k];
      }
    } else if (token >= 8 && type == 2) {
      for (int a = 0; a < 16; ++a) {
        float g = dz[a * 6 + token - 8];
        if (col < 3) sum += g;
        else if (k < factors || ids[a / 2] / 12 == token - 9)
          sum += g * scale * scores[a / 2 * pitch + 3 + (a % 2) * channels + k];
      }
    }
    ds[b * tokens * pitch + i] = sum;
  }
}

} // namespace sets
#include "sets_split.cuh"
namespace sets {
// Mark only profiled builds. CUDA graphs preserve these boundaries even when
// cuBLAS chooses different kernels or more than one kernel per GEMM.
#ifdef PPO_CUPTI
#define SETS_MARK(name) sets_mark_##name<<<1, 1>>>()
__global__ void sets_mark_decode() {}
__global__ void sets_mark_readout() {}
__global__ void sets_mark_end_forward() {}
__global__ void sets_mark_decode_grad() {}
__global__ void sets_mark_color_grad() {}
__global__ void sets_mark_end_backward() {}
#else
#define SETS_MARK(name) ((void)0)
#endif
#ifdef SETS_CHECK_DX
// Compare two independent destinations. The diagnostic never changes the
// gradient consumed by pool(). A serial FMA is a third observation only.
static_assert(PPO_SETS == 6 && !mixed && hidden == 64 && features == 416);
__device__ unsigned dx_errors;
__global__ void check_dx(const float *first, const float *second, const float *dy,
                         const float *weight, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned a = __float_as_uint(first[i]), b = __float_as_uint(second[i]);
  if (a == b || atomicAdd(&dx_errors, 1u) >= 32) return;
  int row = i / features, col = i % features;
  float ref = 0;
  for (int k = 0; k < hidden; ++k)
    ref = __fmaf_rn(dy[row * hidden + k], weight[col * hidden + k], ref);
  printf("sets.dx mismatch row=%d col=%d a=%08x b=%08x xor=%08x fma=%08x\n",
         row, col, a, b, a ^ b, __float_as_uint(ref));
}
#endif

struct Actor {
  cublasHandle_t handle;
  Optimizer &opt;
  BF *input[1] = {alloc<BF>(M * AStride)};
  float *output = alloc<float>(M * 96), *output_grad = alloc<float>(M * 96);
  int *ids = alloc<int>(M * tokens);
  Act *hist = alloc<Act>(M * colors * local), *s = alloc<Act>(M * colors * width);
  Act *aux = auxiliary ? alloc<Act>(M * colors * width) : nullptr;
  Act *pred = auxiliary ? alloc<Act>(M * colors * 18) : nullptr;
  Act *h = alloc<Act>(M * tokens * hidden), *dh = alloc<Act>(M * tokens * hidden);
  float *scores = alloc<float>(M * tokens * pitch);
  Act *dscores = alloc<Act>(M * tokens * pitch);

  static Act *extra(int n) { return large ? alloc<Act>(M * n) : nullptr; }
  Act *s0 = extra(colors * width), *ds = extra(colors * width), *ds0 = extra(colors * width);
  Act *mean = extra(width), *g1 = extra(width), *g2 = extra(width);
  Act *dmean = extra(width), *dg1 = extra(width), *dg2 = extra(width);
  Act *h0 = extra(tokens * hidden), *dh0 = extra(tokens * hidden);
  // Forward and reverse projections share scratch; only the decoder input
  // and post-ReLU activations need to survive until the backward pass.
  Act *x = alloc<Act>(M * (split ? common_dim : tokens * features));
  Act *dx = alloc<Act>(M * (split ? common_dim : tokens * features));
  Act *by_color = split ? extra(colors * hidden) : nullptr;
  Act *shared = split ? extra(hidden) : nullptr;
  float *rank_grad = split ? alloc<float>(M * tokens / tile * 10 * hidden) : nullptr;
  Act *padded = mixed ? alloc<Act>(pitch * hidden) : nullptr;
  float *padded_grad = mixed ? alloc<float>(pitch * hidden) : nullptr;
#ifdef SETS_CHECK_DX
  float *dx_check = alloc<float>(M * tokens * features);
#endif
  Act *w = nullptr;
  cublasLtHandle_t lt{};
  void *workspace = nullptr;
  std::unique_ptr<Fused[]> layers;

  Actor(cublasHandle_t handle, Optimizer &opt, std::mt19937 &rng) : handle(handle), opt(opt) {
    if constexpr (mixed) {
      CHECK(cublasLtCreate(&lt));
      workspace = alloc<char>(Fused::workspace_size);
      layers.reset(new Fused[large ? 12 : 2]);
      for (int i = 0; i < 2; ++i) {
        int rows = i ? M : B;
        if constexpr (!large) {
          layers[i].init(lt, rows * tokens, features, features, nullptr, hidden);
          continue;
        }
        auto layer = layers.get() + 6 * i;
        layer[0].init(lt, rows * colors, local, local, nullptr, width);
        layer[1].init(lt, rows * colors, width, width, nullptr, width);
        layer[2].init(lt, rows, width, width, nullptr, width);
        layer[3].init(lt, rows, width, width, nullptr, width);
        layer[4].init(lt, rows * tokens, features, features, nullptr, hidden);
        layer[5].init(lt, rows * tokens, hidden, hidden, nullptr, hidden);
      }
    }
    this->w = weight_ptr<Act>();
    auto gen = rng;
    std::vector<float> w(sets_weights);
    std::normal_distribution<float> normal;
    for (int i = 0; i < readout; ++i) {
      // Zero new decoder rows without advancing F's random stream.
      if constexpr (length_input)
        if (i >= decoder2 - length_slots * hidden) continue;
      // Keep C's initialization for shared rows. Max starts at zero.
      if constexpr (others) {
        constexpr int start = decoder + 2 * width * hidden;
        if (i >= start && i < start + width * hidden) continue;
      }
      // Start with the same function and RNG stream as mean pooling.
      // The five slices are separate parameters after initialization.
      if constexpr (concat) {
        constexpr int start = decoder + width * hidden;
        if (i >= start && i < start + context * hidden) {
          w[i] = i < start + width * hidden ? normal(gen) * .125f / colors
                                             : w[i - width * hidden];
          continue;
        }
      }
      float sd = i < suit2 ? .25f : i < decoder ? sqrtf(2.f / width) :
                 i < decoder2 ? (large ? sqrtf(2.f / features) : .125f) : sqrtf(2.f / hidden);
      w[i] = normal(gen) * sd;
    }
    for (int i = 0; i < hidden; ++i)
      for (int j = 0; j < 3; ++j)
        w[readout + i * outputs + j] = normal(gen) * (large ? .018f : .05f);
    // Zero queries make the initial pair correction zero. Random draw keys
    // let the placement queries receive a gradient on the first update.
    if constexpr (pairs)
      for (int i = 0; i < hidden; ++i)
        for (int j = 3 + 2 * channels; j < outputs; ++j)
          w[readout + i * outputs + j] = normal(gen) / sqrtf(hidden);
    CHECK(cudaMemcpy(opt.w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    // Preserve the baseline critic initialization and minibatch RNG stream.
    for (int n : {501 * H, H * H, H * H, H * 96}) {
      normal.reset();
      for (int j = 0; j < n; ++j) normal(rng);
    }
  }
  ~Actor() {
    if constexpr (mixed) {
      layers.reset();
      cublasLtDestroy(lt);
      cudaFree(workspace);
    }
  }

  template<class T> T *weight_ptr() {
    if constexpr (std::is_same_v<T, BF>) return opt.bf;
    else return opt.w;
  }

  // Row-major products. Even in mixed mode, gradients of all parameters
  // and the score projection are accumulated and written in FP32.
  template<class T, class Out>
  void mm(int m, int n, int k, const T *a, const T *b, Out *c,
          bool ta = false, bool tb = false) {
    const float one = 1, zero = 0;
    auto opb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    auto opa = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    if constexpr (std::is_same_v<T, float>) {
      CHECK(cublasSgemm(handle, opb, opa, n, m, k, &one, b, tb ? k : n,
                        a, ta ? m : k, &zero, c, n));
    } else {
      constexpr auto dtype = std::is_same_v<Out, BF> ? CUDA_R_16BF : CUDA_R_32F;
      CHECK(cublasGemmEx(handle, opb, opa, n, m, k, &one, b, CUDA_R_16BF,
                         tb ? k : n, a, CUDA_R_16BF, ta ? m : k, &zero, c, dtype,
                         n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
  }
  template<class T>
  void dense(int n, int in, int out, T *a, int start, T *y, int index) {
    if constexpr (std::is_same_v<T, BF>) {
      layers[index].run(lt, workspace, weight_ptr<T>() + start, a, y);
    } else {
      mm(n, out, in, a, opt.w + start, y);
      relu<false><<<blocks(n * out), 256>>>(y);
    }
  }
  void grad(int n, int in, int out, Act *a, int start, Act *y, Act *dy, Act *da) {
    if (y) relu<true><<<blocks(n * out), 256>>>(dy, y);
    mm(in, out, n, a, dy, opt.g + start, true);
    TRACE_BUF("sets.dw", opt.g + start, in * out);
    if (da) {
      mm(n, in, out, dy, w + start, da, false, true);
#ifdef SETS_CHECK_DX
      if (da == dx) {
        mm(n, in, out, dy, w + start, dx_check, false, true);
        check_dx<<<blocks(n * in), 256>>>(da, dx_check, dy, w + start, n * in);
      }
#endif
      TRACE_BUF(da == dx ? "sets.dx" : "sets.da", da, n * in);
    }
  }
  void forward(int rows) {
    int t = rows * tokens, c = rows * colors, base = rows == M ? 6 : 0;
    pack<<<rows, 128>>>(input[0], hist, ids);
    TRACE_BUF("sets.ids", ids, t);
    TRACE_BUF("sets.pack", hist, c * local);
    if constexpr (large) {
      dense(c, local, width, hist, 0, s0, base);
      dense(c, width, width, s0, suit2, s, base + 1);
      aggregate<false><<<rows, width>>>(s, mean);
      dense(rows, width, width, mean, global1, g1, base + 2);
      dense(rows, width, width, g1, global2, g2, base + 3);
    } else mm(c, width, local, hist, w, s);
    TRACE_BUF("sets.s", s, c * width);
    SETS_MARK(decode);
    if constexpr (split) {
      prepare_common<<<blocks(rows * common_dim), 256>>>(input[0], g2, x);
      mm(c, hidden, width, s, w + decoder, by_color);
      mm(rows, hidden, common_dim, x, w + common_w, shared);
      compose<<<rows, hidden>>>(by_color, shared, w + rank_w, ids, h0);
    } else {
      pool<false><<<rows, width>>>(input[0], ids, s, x, g2);
      TRACE_BUF("sets.x", x, t * features);
      dense(t, features, hidden, x, decoder, large ? h0 : h, large ? base + 4 : int(rows == M));
    }
    if constexpr (large) dense(t, hidden, hidden, h0, decoder2, h, base + 5);
    SETS_MARK(readout);
    TRACE_BUF("sets.h", h, t * hidden);
    if constexpr (mixed)
      pad_readout<<<blocks(hidden * pitch), 256>>>(w + readout, padded);
    mm(t, pitch, hidden, h, mixed ? padded : w + readout, scores);
    TRACE_BUF("sets.scores", scores, t * pitch);
    combine<<<rows, 96>>>(scores, ids, output);
    TRACE_BUF("sets.logits", output, rows * 96);
    SETS_MARK(end_forward);
  }
  void backward(int rows) {
    int t = rows * tokens, c = rows * colors;
    uncombine<<<rows, pairs ? 256 : 64>>>(scores, ids, output_grad, dscores);
    TRACE_BUF("sets.dscores", dscores, t * pitch);
    if constexpr (mixed) {
      mm(hidden, pitch, t, h, dscores, padded_grad, true);
      unpad_grad<<<blocks(hidden * outputs), 256>>>(padded_grad, opt.g + readout);
      mm(t, hidden, pitch, dscores, padded, dh, false, true);
    } else grad(t, hidden, outputs, h, readout, nullptr, dscores, dh);
    SETS_MARK(decode_grad);
    TRACE_BUF("sets.dh", dh, t * hidden);
    if constexpr (large) grad(t, hidden, hidden, h0, decoder2, h, dh, dh0);
    if constexpr (split) {
      decompose<<<rows, hidden>>>(ids, h0, dh0, by_color, shared);
      grad(c, width, hidden, s, decoder, nullptr, by_color, ds);
      grad(rows, common_dim, hidden, x, common_w, nullptr, shared, dx);
      unpack_global<<<rows, width>>>(dx, dg2);
      static_assert(!split || (B * tokens % tile == 0 && M * tokens % tile == 0 && hidden % tile == 0));
      rank_tiles<<<dim3(hidden / tile, t / tile), tile>>>(ids, dh0, rank_grad);
      rank_reduce<<<10 * hidden / 32, 32>>>(rank_grad, t / tile, opt.g + rank_w);
    } else {
      grad(t, features, hidden, x, decoder, large ? h0 : h, large ? dh0 : dh, dx);
      if constexpr (auxiliary) {
        // s is the pre-activation. ReLU here and apply its derivative once in pool.
        relu<false><<<blocks(c * width), 256>>>(s);
        mm(c, 18, width, s, w + policy_weights, pred);
#if PPO_SETS == 8
        auxiliary_grad<<<blocks(c * 32), 256>>>(hist, pred, c);
#endif
        grad(c, width, 18, s, policy_weights, nullptr, pred, aux);
      }
      pool<true><<<rows, width>>>(input[0], ids, large ? ds : s, dx, dg2, aux);
    }
    SETS_MARK(color_grad);
    TRACE_BUF("sets.ds", large ? ds : s, c * width);
    if constexpr (large) {
      grad(rows, width, width, g1, global2, g2, dg2, dg1);
      grad(rows, width, width, mean, global1, g1, dg1, dmean);
      aggregate<true><<<rows, width>>>(s, dmean, ds);
      grad(c, width, width, s0, suit2, nullptr, ds, ds0);
      grad(c, local, width, hist, 0, s0, ds0, nullptr);
    } else mm(local, width, c, hist, s, opt.g, true);
    SETS_MARK(end_backward);
    TRACE_BUF("sets.g", opt.g, sets_weights);
  }
};
} // namespace sets
#undef SETS_MARK
