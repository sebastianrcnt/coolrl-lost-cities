#pragma once
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <random>
#include <vector>
using BF = __nv_bfloat16;
#define CHECK(call)                                                            \
  do {                                                                         \
    int status = int(call);                                                    \
    if (status) {                                                              \
      fprintf(stderr, "%s:%d %s failed (%d)\n", __FILE__, __LINE__, #call,     \
              status);                                                         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
__host__ __device__ constexpr int blocks(int n) { return (n + 255) / 256; }
template <class T> T *alloc(size_t n) {
  T *p;
  CHECK(cudaMalloc(&p, n * sizeof(T)));
  CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
#include "trace.cuh"
#ifndef PPO_MODELS
#define PPO_MODELS 1
#endif
constexpr int Models = PPO_MODELS;
static_assert(Models >= 1 && Models <= 8);
// Each z plane owns one model. Constant-fold offsets away in the solo build.
__device__ inline int model_id() { return Models == 1 ? 0 : int(blockIdx.z); }
inline dim3 grid_for(int x, int y = 1) { return dim3(x, y, Models); }
constexpr int H = 512;
#ifdef PPO_CARD_ID
constexpr int actor_outputs = 60 * 12;
#else
constexpr int actor_outputs = 96;
#endif
#ifdef PPO_CARD_INPUT
constexpr int actor_features = 501 + 8 * 16;
#else
constexpr int actor_features = 501;
#endif
constexpr int weights(int in, int out) {
  return (in + 1) * H + 2 * (H + 1) * H + (H + 1) * out;
}

// Only the BF16 compute copy has padding. Keep the original packed layout
// for gradients, Adam and checkpoints. alloc() initializes the gaps to zero.
#ifdef PPO_BIDI
#ifndef BIDI_DEPTH
#define BIDI_DEPTH 2
#endif
#ifndef BIDI_REPEAT
#define BIDI_REPEAT 1
#endif
#ifndef BIDI_WIDTH
#define BIDI_WIDTH 64
#endif
#ifndef BIDI_FFN
#define BIDI_FFN 64
#endif
namespace bidi {
#ifndef BIDI_MIX
#define BIDI_MIX 0
#endif
constexpr int mix_mode=BIDI_MIX;
static_assert(mix_mode>=0 && mix_mode<=2);
constexpr int depth = BIDI_DEPTH, repeats = BIDI_REPEAT, width = BIDI_WIDTH,
              ff = BIDI_FFN;
constexpr int layers = depth * repeats, slab = width * (4 * width + 2 * ff);
#ifdef BIDI_VARIABLE
static_assert(mix_mode==0);
static_assert(depth == 2 && repeats == 2);
constexpr int max_layers = depth * 3;
#else
constexpr int max_layers = layers;
#endif
static_assert(depth >= 1 && depth <= 8 && repeats >= 1 && repeats <= 6);
static_assert((width == 64 || width == 128) &&
              (ff == 64 || ff == 128 || ff == 256 || ff == 512));
#ifndef BIDI_NORM
#define BIDI_NORM 0
#endif
constexpr bool pre = BIDI_NORM != 0, final_norm = BIDI_NORM == 2;
static_assert(BIDI_NORM >= 0 && BIDI_NORM <= 2);
static_assert(!pre || mix_mode == 0);
#ifdef BIDI_VARIABLE
static_assert(!pre);
#endif
constexpr bool standard = !pre && depth == 2 && repeats == 1 && width == 64 && ff == 64 && mix_mode==0;
constexpr char kind = pre ? (final_norm ? 'F' : 'R') :
    (standard ? 'P' : (mix_mode == 1 ? 'U' : (mix_mode == 2 ? 'I' : 'T')));
} // namespace bidi
constexpr int bidi_weights =
    (426 + 12) * bidi::width + bidi::depth * bidi::slab;
#ifdef BIDI_SPLIT_CLIP
static_assert(bidi::depth == 1 && bidi::repeats == 1 && bidi::width == 64 &&
              bidi::ff == 64 && BIDI_NORM == 1);
#endif
#ifdef BIDI_VALUE
__host__ __device__ constexpr int shadow(int i) { return i; }
#else
constexpr int critic_end = bidi_weights + 681 * H;
__host__ __device__ constexpr int shadow(int i) {
  return i + (i >= critic_end ? 7 * H : 0);
}
#endif
#else
#ifdef PPO_SETS
constexpr int sets_weights = (88 + 160 + 3) * 64;
constexpr int critic_end = sets_weights + 681 * H;
__host__ __device__ constexpr int shadow(int i) {
  return i + (i >= critic_end ? 7 * H : 0);
}
#else
constexpr int actor_end = actor_features * H;
constexpr int critic_end = weights(actor_features, actor_outputs) + 681 * H;
__host__ __device__ constexpr int shadow(int i) {
  return i + (i >= actor_end ? 11 * H : 0) + (i >= critic_end ? 7 * H : 0);
}
#endif
#endif
// Align each packed parameter slab. Checkpoints omit the inter-model padding.
#include "card_dims.cuh"
static_assert(PPO_CARD_HEAD >= 0 && PPO_CARD_HEAD <= 7);
constexpr bool use_cards = PPO_CARD_HEAD != 0, use_attention = PPO_CARD_HEAD == 2;
constexpr int card_copies = PPO_CARD_HEAD == 3 ? 8 : 1;
#ifdef PPO_BIDI
static_assert(Models == 1 && !use_cards);
#ifdef BIDI_VALUE
#ifndef BIDI_VALUE_WIDTH
#define BIDI_VALUE_WIDTH 64
#endif
#ifndef BIDI_VALUE_DEPTH
#define BIDI_VALUE_DEPTH 1
#endif
constexpr int value_width = BIDI_VALUE_WIDTH, value_depth = BIDI_VALUE_DEPTH;
static_assert((value_width == 64 || value_width == 128) &&
              value_depth >= 1 && value_depth <= 8);
constexpr int value_slab = value_width * (4 * value_width + 2 * bidi::ff);
constexpr int value_weights = 682 * value_width + value_depth * value_slab;
constexpr int base_weights = bidi_weights + value_weights;
#else
constexpr int base_weights = bidi_weights + weights(681, 1);
#endif
#else
#ifdef PPO_SETS
static_assert(Models == 1 && !use_cards);
constexpr int base_weights = sets_weights + weights(681, 1);
#else
constexpr int base_weights = weights(actor_features, actor_outputs) + weights(681, 1);
#endif
#endif
constexpr int card_weights = (card_dim + 1) * 32 + 33 * 2;
constexpr int head_weights = (use_cards ? card_weights * (card_copies + suit_heads) : 0) +
                             (use_attention ? 4 * 32 * 32 : 0);
constexpr int model_weights = base_weights + head_weights;
constexpr int WStep = (model_weights + 127) / 128 * 128;
constexpr int BFStep = shadow(WStep);
template <bool padded = false>
__global__ void cast_bf(const float *x, BF *y, int n) {
  x += model_id() * (padded ? WStep : n);
  y += model_id() * (padded ? BFStep : n);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[padded ? shadow(i) : i] = BF(x[i]);
}
__global__ void output_bias(float *x, const float *b, int width, int n) {
  x += model_id() * n;
  b += model_id() * WStep;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] += b[i % width];
}
// A warp reads adjacent features. Each group emits one partial bias gradient
// per feature, so no floating-point atomics or strided full-column reads.
template <bool scalar>
__global__ void hidden_grad(const BF *__restrict__ dy,
                            const BF *__restrict__ activation,
                            BF *__restrict__ delta, float *__restrict__ partial,
                            const BF *__restrict__ head,
                            const BF *__restrict__ head_grad) {
  int m = model_id(), rows = gridDim.y * 16;
  if constexpr (scalar) {
    head += m * BFStep;
    head_grad += m * rows;
  } else
    dy += m * rows * H;
  activation += m * rows * H;
  delta += m * rows * H;
  partial += m * (rows / 16) * H;
  int feature = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * 16;
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    int index = (row + j) * 512 + feature;
    float grad = scalar ? float(head[feature]) * float(head_grad[row + j])
                        : float(dy[index]);
    float v = float(activation[index]) > 0 ? grad : 0;
    delta[index] = BF(v);
    sum += v;
  }
  partial[blockIdx.y * 512 + feature] = sum;
}
__global__ void finish_bias(const float *partial, float *db, int chunks) {
  partial += model_id() * chunks * H;
  db += model_id() * WStep;
  int feature = blockIdx.x * 32 + threadIdx.x;
  __shared__ float sums[16][32];
  float sum = 0;
  for (int i = threadIdx.y; i < chunks; i += 16)
    sum += partial[512 * i + feature];
  sums[threadIdx.y][threadIdx.x] = sum;
  __syncthreads();
  if (!threadIdx.y) {
    float total = 0;
    for (int j = 0; j < 16; j++)
      total += sums[j][threadIdx.x];
    db[feature] = total;
  }
}
__device__ float block_sum(float v) {
  __shared__ float s[256];
  int t = threadIdx.x;
  s[t] = v;
  __syncthreads();
  for (int j = 128; j; j >>= 1) {
    if (t < j)
      s[t] += s[t + j];
    __syncthreads();
  }
  return s[0];
}
__global__ void bias_grad(const float *dy, float *db, int width, int rows) {
  dy += model_id() * width * rows;
  db += model_id() * WStep;
  float v = 0;
  for (int r = threadIdx.x; r < rows; r += 256)
    v += dy[r * width + blockIdx.x];
  float sum = block_sum(v);
  if (threadIdx.x == 0)
    db[blockIdx.x] = sum;
}
// One warp owns the same 256 gradient values as one old reduction block.
// Keep its exact 128,64,32,...,1 tree. Explicitly round the squares before
// adding, just as the old shared-memory barrier forced before the sum.
__global__ void squares(const float *g, int n, float *partial) {
  g += model_id() * WStep;
  partial += model_id() * blocks(model_weights);
  int chunk = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (chunk * 256 >= n)
    return;
  int lane = threadIdx.x % 32;
  float x[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = chunk * 256 + lane + 32 * j;
    float v = i < n ? g[i] : 0;
    x[j] = __fmul_rn(v, v);
  }
#pragma unroll
  for (int d = 4; d; d /= 2)
#pragma unroll
    for (int j = 0; j < d; ++j)
      x[j] += x[j + d];
  float sum = x[0];
#pragma unroll
  for (int d = 16; d; d /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, d);
  if (lane == 0)
    partial[chunk] = sum;
}
__global__ void clip_scale(float *partial, int n) {
  partial += model_id() * n;
  float sum = 0;
  for (int j = threadIdx.x; j < n; j += 256)
    sum += partial[j];
  float norm = sqrtf(block_sum(sum));
  if (!threadIdx.x)
    partial[0] = norm > .5f ? .5f / norm : 1;
}
#ifdef BIDI_SPLIT_CLIP
// Each slab begins on a whole reduction block. Retain both raw norms.
__global__ void independent_scales(const float *partial, int n, float *stats) {
  int side = blockIdx.x, boundary = (bidi_weights + 255) / 256;
  float sum = 0;
  for (int j = (side ? boundary : 0) + threadIdx.x;
       j < (side ? n : boundary); j += blockDim.x)
    sum += partial[j];
  float norm = sqrtf(block_sum(sum));
  if (!threadIdx.x) {
    stats[side] = norm > .5f ? .5f / norm : 1.f;
    stats[side + 2] = norm;
  }
}
#endif
// One rate per model, held fixed throughout CUDA graph replay.
__constant__ float learning_rates[Models];
__global__ void adam(float *__restrict__ w, float *__restrict__ m,
                     float *__restrict__ v, const float *__restrict__ g, int n,
                     const float *__restrict__ scale,
                     const float2 *__restrict__ correction, BF *__restrict__ bf) {
  int offset = model_id() * WStep;
  w += offset;
  m += offset;
  v += offset;
  g += offset;
  bf += model_id() * BFStep;
  scale += model_id() * blocks(model_weights);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const auto [cm, cv] = *correction;
#ifdef BIDI_SPLIT_CLIP
  float d = g[i] * scale[i >= bidi_weights];
#else
  float d = g[i] * scale[0];
#endif
  m[i] = .9f * m[i] + .1f * d;
  v[i] = .999f * v[i] + .001f * d * d;
  w[i] -= learning_rates[model_id()] * (m[i] * cm) / (sqrtf(v[i] * cv) + 1e-8f);
  bf[shadow(i)] = BF(w[i]);
}
struct Optimizer {
#ifdef BIDI_SPLIT_CLIP
  float *split = alloc<float>(4);
#endif
#ifdef BIDI_STATS
  float *previous = alloc<float>(bidi_weights);
  void report_blocks(int update) {
    std::vector<float> old(bidi_weights), now(bidi_weights), grad(bidi_weights);
    float scale;
#ifdef BIDI_SPLIT_CLIP
    float stats[4];
    CHECK(cudaMemcpy(stats, split, sizeof(stats), cudaMemcpyDeviceToHost));
    scale = stats[0];
    fprintf(stderr, "clip_stats %d %.9g %.9g %.9g %.9g\n", update,
            stats[2], stats[3], stats[0], stats[1]);
#else
    CHECK(cudaMemcpy(&scale, partial, sizeof(float), cudaMemcpyDeviceToHost));
#endif
    for (auto pair : {std::make_pair(old.data(), previous),
                      std::make_pair(now.data(), w), std::make_pair(grad.data(), g)})
      CHECK(cudaMemcpy(pair.first, pair.second, bidi_weights * sizeof(float),
                       cudaMemcpyDeviceToHost));
    for (int l = 0; l < bidi::depth; ++l) {
      double gg = 0, dd = 0, ww = 0;
      for (int j = 0; j < bidi::slab; ++j) {
        int i = 426 * bidi::width + l * bidi::slab + j;
        double d = double(now[i]) - old[i];
        gg += double(grad[i]) * grad[i];
        dd += d * d;
        ww += double(old[i]) * old[i];
      }
      double rms = sqrt(gg / bidi::slab);
      fprintf(stderr, "block_stats %d %d %.9g %.9g %.9g %.9g\n", update, l+1,
              rms, rms * scale, sqrt(dd / bidi::slab), sqrt(ww / bidi::slab));
    }
  }
#endif
  int count, step = 0;
  float *w, *m, *v, *g, *partial;
  BF *bf;
  Optimizer(int n)
      : count(n), w(alloc<float>(Models * WStep)),
        m(alloc<float>(Models * WStep)), v(alloc<float>(Models * WStep)),
        g(alloc<float>(Models * WStep)),
        partial(alloc<float>(Models * blocks(n) + 1)),
        bf(alloc<BF>(Models * BFStep)) {
    if (n != model_weights)
      abort();
  }
  Optimizer slice(int id) const {
    auto o = *this;
    o.w += id * WStep;
    o.m += id * WStep;
    o.v += id * WStep;
    o.g += id * WStep;
    o.bf += id * BFStep;
    o.partial += id * blocks(count);
    return o;
  }
  // Replaying a graph must advance Adam's step even though kernel arguments
  // are fixed. Refresh one table per epoch with the original CPU rounding.
  template <int batches> void prepare_epoch(float2 *corrections) {
    float2 host[batches];
    for (auto &v : host) {
      ++step;
      v = {1 / (1 - powf(.9f, step)), 1 / (1 - powf(.999f, step))};
    }
    CHECK(cudaMemcpy(corrections, host, sizeof(host), cudaMemcpyHostToDevice));
  }
  void update(const float2 *correction) {
#ifdef BIDI_SPLIT_CLIP
    int a = blocks(bidi_weights), c = blocks(count - bidi_weights);
    squares<<<blocks(a * 32), 256>>>(g, bidi_weights, partial);
    squares<<<blocks(c * 32), 256>>>(g + bidi_weights, count - bidi_weights, partial + a);
    independent_scales<<<2, 256>>>(partial, a + c, split);
    auto scales = split;
#else
    squares<<<grid_for(blocks(blocks(count) * 32)), 256>>>(g, count, partial);
    TRACE_BUF("squares", partial, blocks(count));
    clip_scale<<<grid_for(1), 256>>>(partial, blocks(count));
    auto scales = partial;
#endif
    TRACE_BUF("clip_scale", scales, 1);
#ifdef BIDI_STATS
    CHECK(cudaMemcpyAsync(previous, w, bidi_weights * sizeof(float),
                          cudaMemcpyDeviceToDevice, cudaStreamPerThread));
#endif
    adam<<<grid_for(blocks(count)), 256>>>(w, m, v, g, count, scales,
                                           correction, bf);
    TRACE_BUF("adam.w", w, count);
    TRACE_BUF("adam.m", m, count);
    TRACE_BUF("adam.v", v, count);
    TRACE_BUF("adam.bf", bf,
              shadow(count) - 1); // Final scalar bias uses FP32 only.
  }
};
#include "fused.cuh"
struct Network {
  cudaStream_t stream = cudaStreamPerThread;
  cublasLtHandle_t lt;
  Fused small[Models][3], large[Models][3];
  // Training activations are packed by row. Saved critic observations
  // include the whole rollout between consecutive models.
  int64_t saved_step;
  void *workspace = alloc<char>(Fused::workspace_size);
  int batch;
  cublasHandle_t handle;
  Optimizer &opt;
  int dim[5], offset[4];
  float *output, *output_grad;
  BF *hidden_delta;
  BF *input[4], *delta;
  float *bias_partial;
  BF *scalar_grad;
  int stride;
  Network(cublasHandle_t h, Optimizer &o, int start, int in, int out,
          int capacity, std::mt19937 *rng, int64_t saved_pitch = 0)
      : handle(h), opt(o), dim{in, H, H, H, out} {
    CHECK(cublasLtCreate(&lt));
    batch = capacity;
    saved_step = saved_pitch;

    stride = (in + 15) / 16 * 16;
    bias_partial = alloc<float>(Models * capacity / 16 * H);
    hidden_delta = alloc<BF>(Models * capacity * H);
    scalar_grad = out == 1 ? alloc<BF>(Models * capacity) : nullptr;
    delta = alloc<BF>(Models * capacity * (out > H ? out : H));
    output = alloc<float>(Models * capacity * out);
    output_grad = alloc<float>(Models * capacity * out);
    for (int l = 0; l < 4; l++) {
      input[l] = alloc<BF>(Models * capacity * (l ? dim[l] : stride));
      offset[l] = start;
      int n = dim[l] * dim[l + 1];
      std::vector<float> init(n);
      for (int id = 0; id < Models; id++) {
        // Start with the baseline policy and RNG stream. Extra input weights
        // start at zero and receive ordinary dense gradients from step one.
        int fan_in = dim[l];
#ifdef PPO_CARD_INPUT
        if (out == 96 && l == 0)
          fan_in = 501;
#endif
        std::normal_distribution<float> normal(0, 1 / sqrtf(fan_in));
        int draws = fan_in * dim[l + 1];
#ifdef PPO_CARD_ID
        // Keep the critic and shuffle streams aligned with the slot baseline.
        if (l == 3 && out == actor_outputs) {
          draws = H * 96;
          auto copy = rng[id];
          std::mt19937 extra(copy() ^ 0x91b74e5du);
          for (int j = draws; j < n; ++j)
            init[j] = normal(extra);
          normal.reset();
        }
#endif
        for (int j = 0; j < draws; ++j)
          init[j] = normal(rng[id]);
        CHECK(cudaMemcpy(o.w + id * WStep + start, init.data(),
                         n * sizeof(float), cudaMemcpyHostToDevice));
      }
      start += n + dim[l + 1];
    }
    for (int l = 0; l < 3; l++) {

      int off = offset[l] + dim[l] * H;
      for (int i = 0; i < Models; i++) {
        auto bias = opt.bf + shadow(off) + i * BFStep;
        int k = l ? H : stride;
#ifdef PPO_PURE
        // Critic channels after 466 are always zero. Keep the original
        // leading dimension and full dW shape to preserve reduction order.
        if (!l && in == 681)
          k = 480;
#endif
        small[i][l].init(lt, capacity / 8, k, l ? H : stride, bias);
        large[i][l].init(lt, capacity, k, l ? H : stride, bias);
      }
    }
  }
  ~Network() { cublasLtDestroy(lt); }
  // Column-major: each example is a column.
  void gemm(int m, int n, int k, BF *a, BF *b, float *c, bool ta = false,
            bool tb = false, int ldb = 0) {
    float one = 1, zero = 0;
    const int pitch = ldb ? ldb : (tb ? n : k);
    // Preserve solo cuBLAS reduction order for the output and weight gradients.
    for (int i = 0; i < Models; i++)
      CHECK(cublasGemmEx(handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                         tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &one,
                         a + i * (tb ? m * k : BFStep), CUDA_R_16BF, ta ? k : m,
                         b + i * pitch * (tb ? k : n), CUDA_R_16BF, pitch,
                         &zero, c + i * (tb ? WStep : m * n), CUDA_R_32F, m,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
#ifdef PPO_TRACE
  std::string layer(const char *stage, int l) {
    return std::string(dim[4] == 1 ? "critic." : "actor.") + stage + "." +
           std::to_string(l);
  }
#endif
  float *forward(int rows, BF *saved = nullptr) {
    for (int l = 0; l < 3; l++) {
      for (int i = 0; i < Models; i++) {
        auto x = (l == 0 && saved) ? saved + i * saved_step
                                   : input[l] + i * rows * (l ? H : stride);
        (rows == batch ? large : small)[i][l].run(
            lt, workspace, opt.bf + shadow(offset[l]) + i * BFStep, x,
            input[l + 1] + i * rows * H, stream);
      }
      TRACE_BUF(layer("fused", l), input[l + 1], rows * H);
    }
    int e = dim[4];
    gemm(e, rows, H, opt.bf + shadow(offset[3]), input[3], output);
    TRACE_BUF(layer("gemm", 3), output, rows * e);
    output_bias<<<grid_for(blocks(rows * e)), 256, 0, stream>>>(
        output, opt.w + offset[3] + H * e, e, rows * e);
    TRACE_BUF(layer("output_bias", 3), output, rows * e);
    return output;
  }
  void backward(int rows) {
    for (int l = 3; l >= 0; l--) {
      int d = dim[l], e = dim[l + 1];

      float *db = opt.g + offset[l] + e * d;
      if (l < 3) {
        dim3 grid = grid_for(2, rows / 16);
        if (l == 2 && dim[4] == 1)
          hidden_grad<true>
              <<<grid, 256, 0, stream>>>(nullptr, input[l + 1], delta, bias_partial,
                              opt.bf + shadow(offset[3]), scalar_grad);
        else
          hidden_grad<false><<<grid, 256, 0, stream>>>(hidden_delta, input[l + 1], delta,
                                            bias_partial, nullptr, nullptr);
        TRACE_BUF(layer("hidden_grad", l), delta, rows * H);
        TRACE_BUF(layer("bias_partial", l), bias_partial, rows / 16 * H);
        finish_bias<<<grid_for(16), dim3(32, 16), 0, stream>>>(bias_partial, db,
                                                    rows / 16);
        TRACE_BUF(layer("finish_bias", l), db, e);
      } else {
        bias_grad<<<grid_for(e), 256, 0, stream>>>(output_grad, db, e, rows);
        TRACE_BUF(layer("bias_grad", l), db, e);
        cast_bf<<<grid_for(blocks(rows * e)), 256, 0, stream>>>(
            output_grad, e == 1 ? scalar_grad : delta, rows * e);
        TRACE_BUF(layer("cast_bf", l), e == 1 ? scalar_grad : delta, rows * e);
      }
      gemm(e, d, rows, e == 1 ? scalar_grad : delta, input[l],
           opt.g + offset[l], false, true, l ? d : stride);
      TRACE_BUF(layer("weight_grad", l), opt.g + offset[l], e * d);
      if (l && e != 1) {
        float one = 1, zero = 0;
        for (int i = 0; i < Models; i++)
          CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, d, rows, e, &one,
                             opt.bf + shadow(offset[l]) + i * BFStep,
                             CUDA_R_16BF, e, delta + i * e * rows, CUDA_R_16BF,
                             e, &zero, hidden_delta + i * d * rows, CUDA_R_16BF,
                             d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        TRACE_BUF(layer("hidden_delta", l), hidden_delta, d * rows);
      }
    }
  }
};
