#pragma once
#include "net.cuh"
// SM80+: a warp owns a complete 61x61 attention head. Three padding
// columns are masked. No attention matrix or partial gradient goes to HBM.
namespace bidi {
struct Tile {
  unsigned a[4];
};
struct Acc {
  float x[8];
};
__device__ inline Tile pack(Acc v) {
  Tile t;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    auto z = __floats2bfloat162_rn(v.x[j * 2], v.x[j * 2 + 1]);
    t.a[j] = reinterpret_cast<unsigned &>(z);
  }
  return t;
}
__device__ inline Tile transpose(Tile t) {
  Tile r;
#pragma unroll
  for (int j = 0; j < 4; j++)
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
        : "=r"(r.a[j])
        : "r"(t.a[(j % 2) * 2 + j / 2]));
  return r;
}
// C += A B^T, registers in m16n8k16 row.col fragment order.
__device__ inline void dot(Acc &c, Tile a, Tile b) {
#pragma unroll
  for (int j = 0; j < 2; j++) {
    float *p = c.x + 4 * j;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(p[0]), "+f"(p[1]), "+f"(p[2]), "+f"(p[3])
        : "r"(a.a[0]), "r"(a.a[1]), "r"(a.a[2]), "r"(a.a[3]), "r"(b.a[j]),
          "r"(b.a[j + 2]));
  }
}
template <int stride> __device__ inline Tile read_tile(const BF *p) {
  Tile t;
#pragma unroll
  for (int i = 0; i < 4; i++)
    t.a[i] = *reinterpret_cast<const unsigned *>(p + (i % 2) * 8 * stride +
                                                 i / 2 * 8);
  return t;
}
template <int stride> __device__ inline void write_tile(BF *p, Tile t) {
#pragma unroll
  for (int i = 0; i < 4; i++)
    *reinterpret_cast<unsigned *>(p + (i % 2) * 8 * stride + i / 2 * 8) =
        t.a[i];
}
__device__ inline float quartet(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  return x + __shfl_xor_sync(0xffffffff, x, 2);
}
__device__ inline void probabilities(Acc (&s)[4], int lane) {
#pragma unroll
  for (int row = 0; row < 2; row++) {
    float peak = -INFINITY;
#pragma unroll
    for (int t = 0; t < 4; t++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float &f = s[t].x[row * 2 + (j / 2) * 4 + j % 2];
        if (t == 3 && j >= 2 && 2 * (lane % 4) + j % 2 >= 5)
          f = -INFINITY;
        peak = fmaxf(peak, f);
      }
    }
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
    float z = 0;
#pragma unroll
    for (int t = 0; t < 4; t++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float &f = s[t].x[row * 2 + (j / 2) * 4 + j % 2];
        f = __expf((f - peak) * 0.25f);
        z += f;
      }
    }
    z = __frcp_rn(quartet(z));
#pragma unroll
    for (int t = 0; t < 4; t++) {
#pragma unroll
      for (int j = 0; j < 4; j++)
        s[t].x[row * 2 + (j / 2) * 4 + j % 2] *= z;
    }
  }
}
// At layer zero the same (card, location) pairs recur across games.
// Read their projected vectors from the small per-minibatch dictionary.
template <int width, bool indexed>
__device__ inline Tile fetch(const BF *x, const int *index, int row, int col) {
  if constexpr (!indexed) {
    return read_tile<(3 * width)>(x + row * (3 * width) + col);
  } else {
    Tile t;
#pragma unroll
    for (int i = 0; i < 4; i++)
      t.a[i] = *reinterpret_cast<const unsigned *>(
          x + index[row + i % 2 * 8] * (3 * width) + col + i / 2 * 8);
    return t;
  }
}
template <int width, bool backward, bool last, bool indexed = false, bool split = false>
__global__ void attend(const BF *qkv, BF *mixed, const BF *dy, BF *dqkv,
                       const int *index = nullptr, const BF *query = nullptr,
                       BF *dquery = nullptr) {
  int h = (blockIdx.x * blockDim.x + threadIdx.x) / 32, l = threadIdx.x % 32;
  int row = l / 4, col = (h % (width / 16)) * 16 + l % 4 * 2;
  int token = (h / (width / 16)) * 64 + row;
  constexpr int pitch = split ? (2 * width) : (3 * width);
  int src = token * pitch + col;
  int dst = ((h / (width / 16)) * (last ? 8 : 64) + row) * width + col;
  Tile k[4], v[4];
  Acc dk[4] = {}, dv[4] = {};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if constexpr (split) {
      k[i] = read_tile<(2 * width)>(qkv + src + 16 * i * (2 * width));
      v[i] = read_tile<(2 * width)>(qkv + src + 16 * i * (2 * width) + width);
    } else {
      k[i] = fetch<width, indexed>(qkv, index, token + 16 * i, col + width);
      v[i] = fetch<width, indexed>(qkv, index, token + 16 * i, col + (2 * width));
    }
    if (!backward)
      v[i] = transpose(v[i]);
  }
#pragma unroll 1
  for (int r = 0; r < (last ? 1 : 4); r++) {
    Tile q = {};
    if constexpr (split) {
      q.a[0] = *reinterpret_cast<const unsigned *>(query + dst);
      q.a[2] = *reinterpret_cast<const unsigned *>(query + dst + 8);
    } else
      q = fetch<width, indexed>(qkv, index, token + 16 * r, col);
    Acc p[4] = {};
    if constexpr(mix_mode==0){
#pragma unroll
    for (int i = 0; i < 4; i++)
      dot(p[i], q, k[i]);
    probabilities(p, l);
    }else{
      // Controls keep the same value projection but freeze the mixing matrix.
#pragma unroll
      for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<8;j++){
          int key=i*16+j/4*8+l%4*2+j%2;
          int query_row=r*16+(j/2%2)*8+row;
          p[i].x[j]=mix_mode==1?(key<61?1.f/61:0.f):float(key==query_row);
        }
      }
    }
    int pos = dst + 16 * r * width;
    if constexpr (!backward) {
      Acc a = {};
#pragma unroll
      for (int i = 0; i < 4; i++)
        dot(a, pack(p[i]), v[i]);
      Tile t = pack(a);
      if constexpr (last) {
        *reinterpret_cast<unsigned *>(mixed + pos) = t.a[0];
        *reinterpret_cast<unsigned *>(mixed + pos + 8) = t.a[2];
      } else
        write_tile<width>(mixed + pos, t);
    } else {
      Tile g = {};
      if constexpr (last) {
        g.a[0] = *reinterpret_cast<const unsigned *>(dy + pos);
        g.a[2] = *reinterpret_cast<const unsigned *>(dy + pos + 8);
      } else
        g = read_tile<width>(dy + pos);
      Tile gt = transpose(g);
      Acc dp[4] = {};
      float sums[2] = {};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        dot(dv[i], transpose(pack(p[i])), gt);
        if constexpr(mix_mode==0) dot(dp[i], g, v[i]);
#pragma unroll
        for (int j = 0; j < 8; j++)
          sums[j / 2 % 2] += p[i].x[j] * dp[i].x[j];
      }
      sums[0] = quartet(sums[0]);
      sums[1] = quartet(sums[1]);
      Acc dq = {};
      Tile qt = transpose(q);
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 8; j++)
          dp[i].x[j] = (dp[i].x[j] - sums[j / 2 % 2]) * (.25f * p[i].x[j]);
        Tile ds = pack(dp[i]);
        dot(dq, ds, transpose(k[i]));
        dot(dk[i], transpose(ds), qt);
      }
      if constexpr (split) {
        Tile t = pack(dq);
        *reinterpret_cast<unsigned *>(dquery + dst) = t.a[0];
        *reinterpret_cast<unsigned *>(dquery + dst + 8) = t.a[2];
      } else
        write_tile<(3 * width)>(dqkv + src + r * 16 * (3 * width), pack(dq));
    }
  }
  if constexpr (backward) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if constexpr (split) {
        write_tile<(2 * width)>(dqkv + src + 16 * i * (2 * width), pack(dk[i]));
        write_tile<(2 * width)>(dqkv + src + 16 * i * (2 * width) + width,
                                pack(dv[i]));
      } else {
        if constexpr (last)
          if (i > 0)
            write_tile<(3 * width)>(dqkv + src + 16 * i * (3 * width), Tile{});
        write_tile<(3 * width)>(dqkv + src + 16 * i * (3 * width) + width,
                                pack(dk[i]));
        write_tile<(3 * width)>(dqkv + src + 16 * i * (3 * width) + (2 * width),
                                pack(dv[i]));
      }
    }
  }
}
} // namespace bidi
