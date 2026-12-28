#pragma once
#include "ppo.cuh"
namespace bidi {
template <int width>
__global__ void select_hand(const BF *src, BF *dst) {
  int i = blockIdx.x * 256 + threadIdx.x;
  reinterpret_cast<int4 *>(dst)[i] =
      reinterpret_cast<const int4 *>(src)[i / width * (8 * width) + i % width];
}
template <int width>
__global__ void expand(const BF *src, BF *dst) {
  int i = blockIdx.x * 256 + threadIdx.x;
  reinterpret_cast<int4 *>(dst)[i] =
      i % (8 * width) < width
          ? reinterpret_cast<const int4 *>(
                src)[i / (8 * width) * width + i % (8 * width)]
          : make_int4(0, 0, 0, 0);
}
// The first eight rows are the hand in ascending card-ID order. This
// permutation is equivariant because card identity is encoded before attention.
__global__ void encode(const BF *obs, const BF *w, BF *x, int *inverse,
                       int *index, BF *table) {
  int b = blockIdx.x, t = threadIdx.x;
  obs += b * AStride;
  x += b * 64 * width;
  __shared__ int ids[64], rank[64];
  if (t < 32) {
    int loc[2];
    unsigned held[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int id = t + 32 * i;
      int channel = 0;
#pragma unroll
      for (int c = 1; c < 7; c++)
        if (id < 60 && float(obs[7 * id + c]) != 0)
          channel = c;
      loc[i] = channel;
      held[i] = __ballot_sync(0xffffffff, id < 60 && !channel);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int id = t + 32 * i;
      if (id < 60) {
        int n = (i ? __popc(held[0]) : 0) + __popc(held[i] & ((1u << t) - 1));
        int pos = loc[i] ? 8 + id - n : n;
        ids[id] = 7 * id + loc[i];
        rank[id] = pos;
        if (index)
          index[b * 64 + pos] = 7 * id + loc[i];
        inverse[id * M + b] = pos * 8 + loc[i];
      }
    }
  }
  __syncthreads();
  for (int i = t; i < 60 * (width / 8); i += 256) {
    int c = i / (width / 8), d = i % (width / 8);
    reinterpret_cast<int4 *>(x)[rank[c] * (width / 8) + d] =
        reinterpret_cast<const int4 *>(w)[ids[c] * (width / 8) + d];
  }
  if (t < width) {
    float z = 0;
    int idx[] = {420, 422, 454, 464, 465, 466};
#pragma unroll
    for (int i = 0; i < 6; i++)
      z += float(obs[idx[i]]) * float(w[(420 + i) * width + t]);
    x[60 * width + t] = BF(z);
    if (table) {
      table[(432 + b) * width + t] = BF(z);
      if (t >= 60 && t < 64)
        index[b * 64 + t] = t == 60 ? 432 + b : 420;
      if (b < 420)
        table[b * width + t] = w[b * width + t];
    }
  }
}
// One warp reduces a card's location buckets for 64 games. Fixed order
// avoids atomic contention on the "unknown" bucket.
constexpr int groups = M / 64;
__global__ void bucket(const BF *dx, const int *inv, const BF *obs,
                       float *tmp) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32 + (warp % (width / 64)) * 32;
  warp /= width / 64;
  int group = warp / 61, c = warp % 61;
  float2 sum[7] = {};
#pragma unroll 4
  for (int i = group * 64; i < group * 64 + 64; i++) {
    int code = c < 60 ? inv[c * M + i] : 60 * 8;
    float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(
        dx)[(i * 64 + code / 8) * (width / 2) + lane]);
    if (c < 60) {
#pragma unroll
      for (int j = 0; j < 7; j++)
        if ((code % 8) == j) {
          sum[j].x += v.x;
          sum[j].y += v.y;
        }
    } else {
      int idx[] = {420, 422, 454, 464, 465, 466};
#pragma unroll
      for (int j = 0; j < 6; j++) {
        float f = float(obs[i * AStride + idx[j]]);
        sum[j].x += v.x * f;
        sum[j].y += v.y * f;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 7; j++)
    if (c < 60 || j < 6)
      reinterpret_cast<float2 *>(
          tmp)[(group * 426 + c * 7 + j) * (width / 2) + lane] = sum[j];
}
__global__ void reduce_buckets(const float *tmp, float *grad) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= 426 * width)
    return;
  float x = 0;
#pragma unroll
  for (int j = 0; j < groups; j++)
    x += tmp[j * 426 * width + i];
  grad[i] = x;
}
template <int width, bool hand>
__global__ void add_skip(BF *v, const BF *skip) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int stride = 8 * width / 2;
  int j = hand ? i / stride * stride * 8 + i % stride : i;
  auto dst = reinterpret_cast<__nv_bfloat162 *>(v);
  dst[i] = __hadd2(dst[i], reinterpret_cast<const __nv_bfloat162 *>(skip)[j]);
}
template <int width, bool last, bool back, bool standalone = false>
__global__ void residual(BF *v, BF *skip, float *inv,
                         const BF *norm = nullptr, BF *out = nullptr) {
  int t = blockIdx.x * blockDim.x + threadIdx.x, lane = t % 32, r = t / 32;
  int i = last ? (r / 8 * 64 + r % 8) : r;
  constexpr int pairs = width / 64;
  float2 a[pairs], b[pairs];
  float sum = 0;
#pragma unroll
  for (int j = 0; j < pairs; j++) {
    int pos = r * (width / 2) + lane + 32 * j;
    a[j] = __bfloat1622float2(reinterpret_cast<__nv_bfloat162 *>(v)[pos]);
    if constexpr (back) {
      b[j] = __bfloat1622float2(
          reinterpret_cast<const __nv_bfloat162 *>(norm)[pos]);
      sum += a[j].x * b[j].x + a[j].y * b[j].y;
    } else {
      if constexpr (!standalone) {
        b[j] = __bfloat1622float2(reinterpret_cast<__nv_bfloat162 *>(
            skip)[i * (width / 2) + lane + 32 * j]);
        a[j].x += b[j].x;
        a[j].y += b[j].y;
      }
      sum += a[j].x * a[j].x + a[j].y * a[j].y;
    }
  }
  float s = warp_sum(sum) / width;
  float k = back ? inv[r] : rsqrtf(1.e-5f + s);
  if (!back && !lane)
    inv[r] = k;
#pragma unroll
  for (int j = 0; j < pairs; j++) {
    if constexpr (back) {
      a[j].x -= s * b[j].x;
      a[j].y -= s * b[j].y;
    }
    auto z = __floats2bfloat162_rn(a[j].x * k, a[j].y * k);
    reinterpret_cast<__nv_bfloat162 *>(standalone ? out : v)[r * (width / 2) + lane + 32 * j] = z;
    if (back && skip)
      reinterpret_cast<__nv_bfloat162 *>(
          skip)[i * (width / 2) + lane + 32 * j] = z;
  }
}
template <bool back> __global__ void relu(BF *x, const BF *mask) {
  int i = blockIdx.x * 256 + threadIdx.x;
  auto v = reinterpret_cast<__nv_bfloat162 *>(x)[i];
  auto m = back ? reinterpret_cast<const __nv_bfloat162 *>(mask)[i] : v;
  if (float(m.x) <= 0)
    v.x = BF(0.f);
  if (float(m.y) <= 0)
    v.y = BF(0.f);
  reinterpret_cast<__nv_bfloat162 *>(x)[i] = v;
}
} // namespace bidi
