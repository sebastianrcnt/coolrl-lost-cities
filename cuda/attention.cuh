#pragma once
#include "card_head.cuh"
#include <type_traits>

// Two heads, each spanning half a warp. One block owns a complete hand.
// Packed weights after the shared card MLP: [32,96] Q|K|V, [32,32] output.
namespace attention {
constexpr int qkv_offset = card_weights, proj_offset = qkv_offset + 32 * 96;
constexpr int tokens = M * 8;
struct Cache {
  float *qkv, *prob, *mixed, *residual;
};
__device__ float dot16(float product) {
#pragma unroll
  for (int d = 8; d; d >>= 1)
    product += __shfl_xor_sync(0xffffffff, product, d, 16);
  return product;
}

template <bool training>
__global__ void forward(const float *context, const int *order, const float *w,
                        float *logits, float *inputs, float *hidden, Cache cache) {
  constexpr int rows = training ? M : B;
  int t = threadIdx.x, lane = t % 32, id = model_id();
  int row = blockIdx.x, slot = t / 32;
  int src = training ? order[id * N + row] : row;
  int card = (id * rows + row) * 8 + slot;
  const float *x = context + ((id * N + src) * 8 + slot) * 16;
  w += id * WStep;
  float h = w[cards::h_bias + lane];
#pragma unroll
  for (int j = 0; j < 16; ++j)
    h += x[j] * w[j * 32 + lane];
  h = fmaxf(h, 0.f);
  float q = 0, k = 0, v = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    float z = __shfl_sync(0xffffffff, h, j);
    const float *a = w + qkv_offset + j * 96 + lane;
    q += z * a[0];
    k += z * a[32];
    v += z * a[64];
  }
  __shared__ float keys[256], values[256];
  keys[t] = k;
  values[t] = v;
  __syncthreads();
  float a[8], peak = -INFINITY, sum = 0, mixed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    a[j] = .25f * dot16(q * keys[j * 32 + lane]);
    peak = fmaxf(peak, a[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    sum += (a[j] = expf(a[j] - peak));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float p = a[j] / sum;
    mixed += p * values[j * 32 + lane];
    if constexpr (training)
      if (lane % 16 == 0)
        cache.prob[card * 16 + (lane / 16) * 8 + j] = p;
  }
  float r = h;
#pragma unroll
  for (int j = 0; j < 32; ++j)
    r += __shfl_sync(0xffffffff, mixed, j) * w[proj_offset + j * 32 + lane];
  if constexpr (training) {
    if (lane < 16)
      inputs[card * 16 + lane] = x[lane];
    hidden[card * 32 + lane] = h;
    cache.qkv[card * 96 + lane] = q;
    cache.qkv[card * 96 + lane + 32] = k;
    cache.qkv[card * 96 + lane + 64] = v;
    cache.mixed[card * 32 + lane] = mixed;
    cache.residual[card * 32 + lane] = r;
  }
  float play = warp_sum(r * w[cards::out + 2 * lane]) + w[cards::bias];
  float discard = warp_sum(r * w[cards::out + 2 * lane + 1]) + w[cards::bias + 1];
  if (lane < 12)
    logits[card * 12 + lane] += lane < 6 ? play : discard;
}

__global__ void backward(const float *dz, const float *w, Cache cache,
                         float *dr, float *dqkv) {
  int t = threadIdx.x, lane = t % 32, head = lane / 16;
  int first = (model_id() * M + blockIdx.x) * 8, card = first + t / 32;
  w += model_id() * WStep;
  float p = 0, d = 0;
  for (int j = 0; j < 6; ++j) {
    p += dz[card * 12 + j];
    d += dz[card * 12 + j + 6];
  }
  float grad = p * w[cards::out + 2 * lane] + d * w[cards::out + 2 * lane + 1];
  dr[card * 32 + lane] = grad;
  // Read contiguous weights, then let lanes access the transpose without
  // bank conflicts. Each of the eight query warps reuses the same tile.
  __shared__ float proj[32][33];
  for (int i = t; i < 1024; i += 256)
    proj[i % 32][i / 32] = w[proj_offset + i];
  __syncthreads();
  float dm = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j)
    dm += __shfl_sync(0xffffffff, grad, j) * proj[j][lane];

  __shared__ float q[256], k[256], v[256], upstream[256];
  __shared__ float prob[8][16], ds[8][16];
  q[t] = cache.qkv[card * 96 + lane];
  k[t] = cache.qkv[card * 96 + 32 + lane];
  v[t] = cache.qkv[card * 96 + 64 + lane];
  upstream[t] = dm;
  if (lane < 16)
    prob[t / 32][lane] = cache.prob[card * 16 + lane];
  __syncthreads();
  float dp[8], mean = 0, dq = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    dp[j] = dot16(dm * v[32 * j + lane]);
    mean += prob[t / 32][head * 8 + j] * dp[j];
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float s = .25f * prob[t / 32][head * 8 + j] * (dp[j] - mean);
    dq += s * k[j * 32 + lane];
    if (lane % 16 == 0)
      ds[t / 32][head * 8 + j] = s;
  }
  // Transpose query/key roles after all score derivatives are available.
  __syncthreads();
  float dk = 0, dv = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    dk += ds[j][head * 8 + t / 32] * q[j * 32 + lane];
    dv += prob[j][head * 8 + t / 32] * upstream[j * 32 + lane];
  }
  dqkv[card * 96 + lane] = dq;
  dqkv[card * 96 + lane + 32] = dk;
  dqkv[card * 96 + lane + 64] = dv;
}

struct Head : cards::Head {
  Cache cache;
  float *dr, *dqkv, *dh;
  void init(Optimizer &opt, const std::mt19937 *rng) {
    cards::Head::init(opt, rng);
    cache = {alloc<float>(Models * tokens * 96), alloc<float>(Models * tokens * 16),
             alloc<float>(Models * tokens * 32), alloc<float>(Models * tokens * 32)};
    dr = alloc<float>(Models * tokens * 32);
    dqkv = alloc<float>(Models * tokens * 96);
    dh = alloc<float>(Models * tokens * 32);
    for (int i = 0; i < Models; ++i) {
      auto copy = rng[i];
      std::mt19937 gen(copy() ^ 0xa77e1234u);
      std::normal_distribution<float> normal(0, 1 / sqrtf(32.f));
      float initial[4 * 32 * 32];
      for (float &x : initial)
        x = normal(gen);
      CHECK(cudaMemcpy(opt.w + i * WStep + base_weights + qkv_offset,
                       initial, sizeof(initial), cudaMemcpyHostToDevice));
    }
  }
  void apply(Network &actor, int t) {
    forward<false><<<grid_for(B), 256>>>(context + t * B * 128, nullptr,
        actor.opt.w + base_weights, actor.output, nullptr, nullptr, {});
  }
  void train(Network &actor, const int *order) {
    forward<true><<<grid_for(M), 256>>>(context, order, actor.opt.w + base_weights,
        actor.output, inputs, hidden, cache);
  }
  void gradients(cublasHandle_t handle, Optimizer &opt, const float *dz) {
    backward<<<grid_for(M), 256>>>(dz, opt.w + base_weights, cache, dr, dqkv);
    const float one = 1, zero = 0;
    for (int i = 0; i < Models; ++i) {
      int offset = i * WStep + base_weights, start = i * tokens;
      // Column-major cuBLAS sees the transpose of each packed matrix.
      CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 32, 32, tokens,
                        &one, dr + start * 32, 32, cache.mixed + start * 32, 32,
                        &zero, opt.g + offset + proj_offset, 32));
      CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 96, 32, tokens,
                        &one, dqkv + start * 96, 96, hidden + start * 32, 32,
                        &zero, opt.g + offset + qkv_offset, 96));
      CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 32, tokens, 96,
                        &one, opt.w + offset + qkv_offset, 96, dqkv + start * 96,
                        96, &zero, dh + start * 32, 32));
    }
    cards::backward<<<grid_for(cards::chunks / 4), 128>>>(dz, inputs, hidden,
        opt.w + base_weights, partial, cache.residual, dh);
    cards::reduce<<<grid_for(card_weights), 256>>>(partial, opt.g + base_weights);
  }
  void gradient(Network &actor) {
    gradients(actor.handle, actor.opt, actor.output_grad);
  }
};
} // namespace attention

using ActiveHead = std::conditional_t<use_attention, attention::Head, cards::Head>;
