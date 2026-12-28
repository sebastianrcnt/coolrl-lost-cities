#pragma once
#include "bidi_attention.cuh"
namespace bidi {
__device__ inline float2 unpack(unsigned bits) {
  return __bfloat1622float2(reinterpret_cast<__nv_bfloat162 &>(bits));
}
__device__ inline unsigned pairbits(float x, float y) {
  auto v = __floats2bfloat162_rn(x, y);
  return reinterpret_cast<unsigned &>(v);
}
// A 16x64 strip stays in one warp for projection, RMSNorm, FFN and RMSNorm.
// Keep the same tree as warp_sum in the stand-alone normalization kernel.
__device__ inline void add_norm(Tile (&v)[4], const Tile (&skip)[4], float *inv,
                                int row, int lane) {
#pragma unroll
  for (int r = 0; r < 2; r++) {
    float2 value[8];
    float ss[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float2 a = unpack(v[i / 2].a[r + 2 * (i % 2)]);
      float2 b = unpack(skip[i / 2].a[r + 2 * (i % 2)]);
      a.x += b.x;
      a.y += b.y;
      ss[i] = a.x * a.x + a.y * a.y;
      value[i] = a;
    }
    float s = ((ss[0] + ss[4]) + (ss[2] + ss[6])) +
              ((ss[1] + ss[5]) + (ss[3] + ss[7]));
    s += __shfl_xor_sync(0xffffffff, s, 2);
    s += __shfl_xor_sync(0xffffffff, s, 1);
    float z = rsqrtf(1.e-5f + s / 64.f);
    if (!(lane % 4))
      inv[row + r * 8] = z;
#pragma unroll
    for (int i = 0; i < 8; i++)
      v[i / 2].a[r + 2 * (i % 2)] = pairbits(value[i].x * z, value[i].y * z);
  }
}
template <bool activate, int stride = 64>
__device__ inline void linear(Tile (&v)[4], const BF *w) {
  Tile result[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    Acc a = {};
#pragma unroll
    for (int k = 0; k < 4; k++)
      dot(a, v[k], transpose(read_tile<stride>(w + k * 16 * stride + j * 16)));
    if constexpr (activate) {
#pragma unroll
      for (int i = 0; i < 8; i++)
        a.x[i] = fmaxf(0.f, a.x[i]);
    }
    result[j] = pack(a);
  }
#pragma unroll
  for (int j = 0; j < 4; j++)
    v[j] = result[j];
}
template <bool save, bool last>
__global__ void fused_path(const BF *w, const BF *skip, const BF *mix, BF *mid,
                           BF *hidden, BF *y, float *ia, float *ib) {
  int l = threadIdx.x % 32;
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16 + l / 4;
  int o = row * 64 + l % 4 * 2;
  int wi = l / 4 * 64 + l % 4 * 2;
  Tile v[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[i] = read_tile<64>(mix + o + i * 16);
  linear<false>(v, w + wi);
  Tile residual_in[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if constexpr (last) {
      // A 16-row strip spans the eight hand slots of two games.
      const BF *p = skip + (row / 8 * 64 + row % 8) * 64 + l % 4 * 2 + i * 16;
#pragma unroll
      for (int j = 0; j < 4; j++)
        residual_in[i].a[j] =
            *reinterpret_cast<const unsigned *>(p + (j % 2) * 4096 + j / 2 * 8);
    } else
      residual_in[i] = read_tile<64>(skip + o + i * 16);
  }
  if constexpr (pre) {
    // Keep the unnormalized residual while the FFN reads its RMSNorm.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto a = unpack(v[i].a[j]), b = unpack(residual_in[i].a[j]);
        residual_in[i].a[j] = pairbits(a.x + b.x, a.y + b.y);
      }
      v[i] = {};
    }
  }
  add_norm(v, residual_in, ia, row, l);
  // Preserve the second residual across the FFN.
  Tile before[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    before[i] = v[i];
    if constexpr (save)
      write_tile<64>(mid + o + i * 16, v[i]);
  }
  // Stream hidden channels in 64-wide panels. Project each panel back
  // immediately and keep the running sum in FP32 until the final panel.
  Acc down[4] = {};
#pragma unroll 1
  for (int start = 0; start < ff; start += 64) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      v[i] = before[i];
    linear<true, ff>(v, w + 4096 + l / 4 * ff + l % 4 * 2 + start);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if constexpr (save)
        write_tile<ff>(hidden + row * ff + l % 4 * 2 + start + i * 16, v[i]);
#pragma unroll
      for (int j = 0; j < 4; j++)
        dot(down[j], v[i],
            transpose(read_tile<64>(w + 4096 + 64 * ff + wi +
                                    (start + i * 16) * 64 + j * 16)));
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    if constexpr (pre) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto s = unpack(residual_in[j].a[i]);
        down[j].x[2*i] += s.x;
        down[j].x[2*i+1] += s.y;
      }
      before[j] = {};
    }
    v[j] = pack(down[j]);
  }
  if constexpr (!pre || (last && final_norm))
    add_norm(v, before, ib, row, l);
#pragma unroll
  for (int i = 0; i < 4; i++)
    write_tile<64>(y + o + i * 16, v[i]);
}

__device__ inline void norm_vjp(Tile (&v)[4], const BF *norm, const float *inv,
                                int row) {
#pragma unroll
  for (int r = 0; r < 2; r++) {
    float2 g[8], n[8];
    float ss[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      g[i] = unpack(v[i / 2].a[r + 2 * (i % 2)]);
      n[i] = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(norm + r * 8 * 64 + i * 8));
      ss[i] = g[i].x * n[i].x + g[i].y * n[i].y;
    }
    float s = ((ss[0] + ss[4]) + (ss[2] + ss[6])) +
              ((ss[1] + ss[5]) + (ss[3] + ss[7]));
    s += __shfl_xor_sync(0xffffffff, s, 2);
    s += __shfl_xor_sync(0xffffffff, s, 1);
    float z = inv[row + 8 * r];
#pragma unroll
    for (int i = 0; i < 8; i++)
      v[i / 2].a[r + 2 * (i % 2)] = pairbits((g[i].x - s / 64.f * n[i].x) * z,
                                             (g[i].y - s / 64.f * n[i].y) * z);
  }
}
// Backpropagate activation gradients without materializing the intermediate
// matmuls. Only cotangents needed for weight reductions are written out.
template <bool gate, bool add>
__device__ inline void linear_vjp(Tile (&v)[4], const BF *w, const BF *hidden,
                                  const Tile (&skip)[4]) {
  Tile out[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    Acc a = {};
#pragma unroll
    for (int k = 0; k < 4; k++)
      dot(a, v[k], read_tile<64>(w + j * 16 * 64 + k * 16));
    if constexpr (gate) {
      Tile mask = read_tile<ff>(hidden + j * 16);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto m = unpack(mask.a[i]);
        if (m.x <= 0)
          a.x[2 * i] = 0;
        if (m.y <= 0)
          a.x[2 * i + 1] = 0;
      }
    }
    if constexpr (add) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        auto s = unpack(skip[j].a[i]);
        a.x[2 * i] += s.x;
        a.x[2 * i + 1] += s.y;
      }
    }
    out[j] = pack(a);
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[i] = out[i];
}
__global__ void fused_vjp(const BF *w, BF *d, BF *e, BF *f, BF *res,
                          const BF *mid, const BF *hidden, const BF *y,
                          const float *ia, const float *ib) {
  int l = threadIdx.x % 32;
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16 + l / 4;
  int o = row * 64 + l % 4 * 2;
  w += l / 4 * 64 + l % 4 * 2;
  Tile v[4], skip[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    v[i] = read_tile<64>(d + o + i * 16);
  if constexpr (!pre)
    norm_vjp(v, y + o, ib, row);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    skip[i] = v[i];
    write_tile<64>(e + o + i * 16, v[i]);
  }
  Acc up[4] = {};
#pragma unroll 1
  for (int start = 0; start < ff; start += 64) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      v[i] = skip[i];
    int pos = row * ff + l % 4 * 2 + start;
    linear_vjp<true, false>(v, w + 4096 + 64 * ff + start * 64, hidden + pos,
                            skip);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      write_tile<ff>(f + pos + i * 16, v[i]);
#pragma unroll
      for (int j = 0; j < 4; j++)
        dot(up[j], v[i],
            read_tile<ff>(w + 4096 + l / 4 * (ff - 64) + j * 16 * ff + start +
                          i * 16));
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      if constexpr (!pre) {
        float2 s = unpack(skip[j].a[i]);
        up[j].x[i * 2] += s.x;
        up[j].x[i * 2 + 1] += s.y;
      }
    v[j] = pack(up[j]);
  }
  norm_vjp(v, mid + o, ia, row);
  if constexpr (pre) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto a = unpack(v[i].a[j]), b = unpack(skip[i].a[j]);
        v[i].a[j] = pairbits(a.x + b.x, a.y + b.y);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
    write_tile<64>(d + o + i * 16, v[i]);
  linear_vjp<false, false>(v, w, nullptr, skip);
#pragma unroll
  for (int i = 0; i < 4; i++)
    write_tile<64>(res + o + i * 16, v[i]);
}
} // namespace bidi
