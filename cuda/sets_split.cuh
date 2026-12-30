#pragma once

namespace sets {
// Decoder input = [color, global, one-hot rank, other observation fields].
// W*x = color_projection[c] + common_projection + rank_embedding[r].
// The stock has no color/rank. Summing incoming gradients over repeated
// features gives the adjoint without atomics or a [batch,14,544] buffer.
constexpr int common_dim = features - width;
constexpr int common_w = decoder + width * hidden;
constexpr int rank_w = common_w + width * hidden;

__global__ void prepare_common(const BF *obs, const Act *g, Act *common) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int row = i / common_dim, j = i % common_dim;
  int k = j - width;
  float value = k < 0 ? float(g[row * width + j]) :
                k < 10 ? 0.f : k < 13 ? float(obs[row * AStride + 420 + k - 10]) :
                k < 31 ? float(obs[row * AStride + 453 + k - 13]) : 1.f;
  common[i] = Act(value);
}

__global__ void compose(const Act *local_proj, const Act *shared_proj, const Act *rank_table,
                        const int *ids, Act *pre) {
  // One block per state. Each thread keeps its shared projection live
  // for all candidates and looks up the color and rank in the same order.
  int b = blockIdx.x, k = threadIdx.x;
  float common = float(shared_proj[b * hidden + k]);
#pragma unroll
  for (int j = 0; j < tokens; ++j) {
    int token = b * tokens + j;
    int id = ids[token], c = j < 8 ? id / 12 : j - 9;
    float v = common;
    if (c >= 0) v += float(local_proj[(b * colors + c) * hidden + k]);
    if (id >= 0) v += float(rank_table[rank(id) * hidden + k]);
    pre[token * hidden + k] = Act(fmaxf(v, 0.f));
  }
}

__global__ void decompose(const int *ids, const Act *pre, Act *delta, Act *color_grad,
                          Act *shared_grad) {
  int b = blockIdx.x, k = threadIdx.x;
  float dc[colors] = {}, total = 0;
#pragma unroll
  for (int j = 0; j < tokens; ++j) {
    int token = b * tokens + j;
    int c = j < 8 ? ids[token] / 12 : j - 9;
    int i = token * hidden + k;
    float d = float(pre[i]) > 0.f ? float(delta[i]) : 0.f;
    delta[i] = Act(d);
    total += d;
#pragma unroll
    for (int s = 0; s < colors; ++s)
      if (s == c) dc[s] += d;
  }
  for (int c = 0; c < colors; ++c)
    color_grad[(b * colors + c) * hidden + k] = Act(dc[c]);
  shared_grad[b * hidden + k] = Act(total);
}

// The rank embedding has just ten rows. Avoid a large, very skinny
// one-hot GEMM by accumulating a small histogram per tile, then reducing
// tiles in a fixed order (no floating-point atomics).
constexpr int tile = 128;
__global__ void rank_tiles(const int *ids, const Act *delta, float *partial) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int start = blockIdx.y * tile;
  __shared__ int ranks[tile];
  int card = ids[start + threadIdx.x];
  ranks[threadIdx.x] = card < 0 ? -1 : rank(card);
  __syncthreads();
  float sums[10] = {};
#pragma unroll 8
  for (int i = 0; i < tile; ++i) {
    float d = float(delta[(start + i) * hidden + col]);
#pragma unroll
    for (int k = 0; k < 10; ++k)
      if (ranks[i] == k) sums[k] += d;
  }
  for (int k = 0; k < 10; ++k)
    partial[(blockIdx.y * 10 + k) * hidden + col] = sums[k];
}

__global__ void rank_reduce(const float *partial, int chunks, float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float sum = 0;
#pragma unroll 8
  for (int j = 0; j < chunks; ++j) sum += partial[j * 10 * hidden + i];
  out[i] = sum;
}

__global__ void unpack_global(const Act *src, Act *dst) {
  int b = blockIdx.x, k = threadIdx.x;
  dst[b * width + k] = src[b * common_dim + k];
}

// Pad the narrow final GEMM for tensor cores without changing checkpoints.
__global__ void pad_readout(const Act *src, Act *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden * pitch)
    dst[i] = i % pitch < outputs ? src[i / pitch * outputs + i % pitch] : Act(0.f);
}
__global__ void unpad_grad(const float *src, float *dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < hidden * outputs) dst[i] = src[i / outputs * pitch + i % outputs];
}
} // namespace sets
