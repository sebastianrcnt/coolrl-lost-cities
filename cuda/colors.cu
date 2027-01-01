// The color transformer of src/lost_cities_jax/colors.py for NVIDIA GPUs from Ampere on.
//
// One warp owns 48 tokens, the 6 tokens of 8 positions, from input to output. Attention
// never leaves the warp, so nothing waits. All products use m16n8k16 tensor instructions.
// Rows are stored in the order in which these return and expect them: 16 x 16 tiles with
// 16 bytes per lane. Lane t holds rows t / 4 and t / 4 + 8, columns t % 4 * 2 and the next,
// and the same 8 columns later. Results therefore serve as inputs without rearranging.
//
// The tensor cores are rarely the limit. Memory traffic and spilled registers are, so the
// passes keep rows in shared memory and compute some values again instead of storing them.
#include <cuda_bf16.h>

#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using BF = uint16_t;
constexpr int D = 128, Heads = 4, K = 6, View = 501, CriticView = 681;
constexpr int Seats = 8, Tiles = 3;      // positions and 16-row tiles of a warp
constexpr int Warps = 4;                 // of a group in the passes
constexpr int Crew = 8, Parts = 16;      // warps of a group and partial sums for gradients
constexpr int Shelf = 32;                // tiles that a crew shares at a time
constexpr int Hand = 8, Rank = 8, Move = 2 + Rank, Draw = 24 * Move, Out = 256;
// Without scores every token averages all tokens equally, and queries and keys get no gradient.
#ifdef UNIFORM
constexpr float Scale = 0;
extern "C" int color_uniform() { return 1; }
#else
constexpr float Scale = 0.17677669529663687f;
extern "C" int color_uniform() { return 0; }
#endif
constexpr float Couple = 0.35355339059327373f;
constexpr int MaxDepth = 8;

using Quad = uint4;  // a lane's share of a tile
struct Sum {
  float x[4];  // a lane's share of 16 x 8 results: two of row t / 4, two of row t / 4 + 8
};
__device__ inline float up(BF x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline float low(uint32_t x) { return __uint_as_float(x << 16); }
__device__ inline float high(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }
__device__ inline uint32_t join(float a, float b) {
  auto z = __floats2bfloat162_rn(a, b);
  return reinterpret_cast<uint32_t &>(z);
}
__device__ inline uint32_t &word(Quad &q, int i) { return (&q.x)[i]; }
__device__ inline uint32_t word(const Quad &q, int i) { return (&q.x)[i]; }
__device__ inline void mma(Sum &c, const Quad &a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ inline uint32_t flip(uint32_t x) {  // transpose 8 x 8 values
  uint32_t y;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ inline Quad flip(const Quad &q) {
  return {flip(q.x), flip(q.z), flip(q.y), flip(q.w)};
}
// Two neighboring 16 x 8 results form a tile.
__device__ inline Quad tile(const Sum &a, const Sum &b) {
  return {join(a.x[0], a.x[1]), join(a.x[2], a.x[3]), join(b.x[0], b.x[1]), join(b.x[2], b.x[3])};
}
__device__ inline void split(const Quad &q, Sum &a, Sum &b) {
  a = {low(q.x), high(q.x), low(q.y), high(q.y)};
  b = {low(q.z), high(q.z), low(q.w), high(q.w)};
}
__device__ inline float quartet(float x) {  // sum over the lanes that share rows
  x += __shfl_xor_sync(~0u, x, 1);
  return x + __shfl_xor_sync(~0u, x, 2);
}
__device__ inline float quartet_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(~0u, x, 1));
  return fmaxf(x, __shfl_xor_sync(~0u, x, 2));
}

// Rows with C columns, as one warp sees them.
template <int C> struct Rows {
  Quad *p;
  __device__ Rows(BF *base, int warp, int lane)
      : p(reinterpret_cast<Quad *>(base) + size_t(warp) * Tiles * (C / 16) * 32 + lane) {}
  __device__ Quad get(int m, int c) const { return p[(m * (C / 16) + c) * 32]; }
  __device__ void put(int m, int c, const Quad &q) const { p[(m * (C / 16) + c) * 32] = q; }
};
struct Matrix {  // packed weights: groups of 32 outputs, then 16 inputs, then lanes
  const Quad *p;
  int inputs;  // in tiles of 16
};
// c[row tile][output / 8] += a W for 32 outputs. `from` is the first input tile of a.
template <int N>
__device__ inline void product(Sum (&c)[Tiles][4], const Quad (&a)[Tiles][N], Matrix w, int group,
                               int from, int lane) {
  const Quad *p = w.p + (group * w.inputs + from) * 64 + lane;
#pragma unroll
  for (int k = 0; k < N; k++) {
    Quad b[2] = {p[k * 64], p[k * 64 + 32]};
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int m = 0; m < Tiles; m++)
        mma(c[m][j], a[m][k], word(b[j / 2], j % 2 * 2), word(b[j / 2], j % 2 * 2 + 1));
  }
}
template <int N, int C>
__device__ inline void load(Quad (&a)[Tiles][N], const Rows<C> &x, int from = 0) {
#pragma unroll
  for (int m = 0; m < Tiles; m++)
#pragma unroll
    for (int k = 0; k < N; k++) a[m][k] = x.get(m, from + k);
}
// The same with rows from a(tile, column tile). w points to the first weights of the lane.
template <int N, class A>
__device__ inline void product(Sum (&c)[Tiles][4], A a, const Quad *w) {
#pragma unroll
  for (int k = 0; k < N; k++) {
    Quad b[2] = {w[k * 64], w[k * 64 + 32]};
#pragma unroll
    for (int m = 0; m < Tiles; m++) {
      Quad x = a(m, k);
#pragma unroll
      for (int j = 0; j < 4; j++) mma(c[m][j], x, word(b[j / 2], j % 2 * 2), word(b[j / 2], j % 2 * 2 + 1));
    }
  }
}
__device__ inline Quad times(const Quad &q, const float *f) {  // rows t / 4 and t / 4 + 8
  return {join(low(q.x) * f[0], high(q.x) * f[0]), join(low(q.y) * f[1], high(q.y) * f[1]),
          join(low(q.z) * f[0], high(q.z) * f[0]), join(low(q.w) * f[1], high(q.w) * f[1])};
}
// Factors that divide rows by their root mean square.
template <int M> __device__ inline void factors(const Quad (&a)[M][8], float (&r)[M][2]) {
#pragma unroll
  for (int m = 0; m < M; m++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float s = 0;
#pragma unroll
      for (int k = 0; k < 16; k++) {
        uint32_t x = word(a[m][k / 2], k % 2 * 2 + i);
        s += low(x) * low(x) + high(x) * high(x);
      }
      r[m][i] = rsqrtf(quartet(s) / D + 1e-5f);
    }
}
__device__ inline void normalize(Quad (&a)[Tiles][8], float (&r)[Tiles][2]) {
  factors(a, r);
#pragma unroll
  for (int m = 0; m < Tiles; m++)
#pragma unroll
    for (int k = 0; k < 8; k++) a[m][k] = times(a[m][k], r[m]);
}
// The gradient that passes through x = r h, the normalized row, to h: r dx less its part
// along x, plus g. dx already contains the factor r. Kernels wait for memory much longer
// than they compute, so rows are loaded together, but few enough to stay in registers.
template <class DX, class X, class G, class Put>
__device__ inline void through_norm(DX dx, X normal, G g, Put put) {
#pragma unroll 1
  for (int m = 0; m < Tiles; m++) {
    Quad x[8], y[8];
#pragma unroll
    for (int k = 0; k < 8; k++) x[k] = normal(m, k), y[k] = dx(m, k);
    float along[2] = {};
#pragma unroll
    for (int k = 0; k < 8; k++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t a = word(x[k], i), b = word(y[k], i);
        along[i % 2] += low(a) * low(b) + high(a) * high(b);
      }
    }
    along[0] = -quartet(along[0]) / D, along[1] = -quartet(along[1]) / D;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      Quad old = g(m, k);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t a = word(x[k], i), b = word(y[k], i), &z = word(old, i);
        z = join(low(z) + low(b) + along[i % 2] * low(a), high(z) + high(b) + along[i % 2] * high(a));
      }
      put(m, k, old);
    }
  }
}
__device__ inline void load_scaled(Quad (&a)[Tiles][8], const Rows<D> &x, const float (&r)[Tiles][2]) {
  load(a, x);
#pragma unroll
  for (int m = 0; m < Tiles; m++)
#pragma unroll
    for (int k = 0; k < 8; k++) a[m][k] = times(a[m][k], r[m]);
}
// 48 rows x 128 columns in shared memory. Registers would hold them too, but then the
// compiler spills others, and that costs more than anything else here.
struct Held {
  Quad *p;
  __device__ Quad &operator()(int m, int k) const { return p[(m * 8 + k) * 32]; }
  template <int C> __device__ void load(const Rows<C> &x, int from = 0) const {
#pragma unroll 1
    for (int m = 0; m < Tiles; m++)
#pragma unroll
      for (int k = 0; k < 8; k++) (*this)(m, k) = x.get(m, from + k);
  }
  // Divide the rows by their root mean square and return the factors.
  __device__ void normalize(const Rows<D> &x, float (&r)[Tiles][2]) const {
#pragma unroll
    for (int m = 0; m < Tiles; m++) {
      Quad a[1][8];
      float f[1][2];
#pragma unroll
      for (int k = 0; k < 8; k++) a[0][k] = x.get(m, k);
      factors(a, f);
      r[m][0] = f[0][0], r[m][1] = f[0][1];
#pragma unroll
      for (int k = 0; k < 8; k++) (*this)(m, k) = times(a[0][k], f[0]);
    }
  }
};
__device__ inline void start(Sum (&c)[Tiles][4], const Quad (&old)[Tiles][2]) {
#pragma unroll
  for (int m = 0; m < Tiles; m++) split(old[m][0], c[m][0], c[m][1]), split(old[m][1], c[m][2], c[m][3]);
}

// Attention of one head. Pairs of row tiles further apart than one share no position.
#define PAIRS(m, n)                      \
  _Pragma("unroll") for (int m = 0; m < Tiles; m++) \
    _Pragma("unroll") for (int n = 0; n < Tiles; n++) if (m - n <= 1 && n - m <= 1)
using Scores = Sum[Tiles][Tiles][2];
using Mixer = Quad[Tiles][Tiles];
using Half = Quad[Tiles][2];  // 48 rows x 32 columns
__device__ inline void scores(Scores &s, const Half &x, const Half &y) {  // x y^T
  PAIRS(m, n)
#pragma unroll
  for (int j = 0; j < 2; j++) {
    s[m][n][j] = {};
#pragma unroll
    for (int k = 0; k < 2; k++) mma(s[m][n][j], x[m][k], word(y[n][k], j), word(y[n][k], j + 2));
  }
}
template <class F> __device__ inline void each(int m, int lane, F f) {  // f(tile, half, value, row, on)
#pragma unroll
  for (int n = 0; n < Tiles; n++)
    if (m - n <= 1 && n - m <= 1)
#pragma unroll
      for (int j = 0; j < 2; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          int row = m * 16 + lane / 4 + i / 2 * 8, col = n * 16 + j * 8 + lane % 4 * 2 + i % 2;
          f(n, j, i, i / 2, row / K == col / K);
        }
}
__device__ inline void softmax(Scores &s, Mixer &p, int lane) {
#pragma unroll
  for (int m = 0; m < Tiles; m++) {
    float most[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    each(m, lane, [&](int n, int j, int i, int row, bool on) {
      if (on) most[row] = fmaxf(most[row], s[m][n][j].x[i]);
    });
    most[0] = quartet_max(most[0]), most[1] = quartet_max(most[1]);
    each(m, lane, [&](int n, int j, int i, int row, bool on) {
      float &x = s[m][n][j].x[i];
      x = on ? expf(Scale * (x - most[row])) : 0;
      sum[row] += x;
    });
    sum[0] = 1 / quartet(sum[0]), sum[1] = 1 / quartet(sum[1]);
    each(m, lane, [&](int n, int j, int i, int row, bool) { s[m][n][j].x[i] *= sum[row]; });
#pragma unroll
    for (int n = 0; n < Tiles; n++)
      if (m - n <= 1 && n - m <= 1) p[m][n] = tile(s[m][n][0], s[m][n][1]);
  }
}
__device__ inline void halves(Half &to, const Sum (&c)[Tiles][4]) {
#pragma unroll
  for (int m = 0; m < Tiles; m++) to[m][0] = tile(c[m][0], c[m][1]), to[m][1] = tile(c[m][2], c[m][3]);
}
// p v, or p^T v with Transposed.
template <bool Transposed> __device__ inline void mix(Half &to, const Mixer &p, const Half &v) {
  Sum c[Tiles][4] = {};
  Half t;
#pragma unroll
  for (int m = 0; m < Tiles; m++)
#pragma unroll
    for (int k = 0; k < 2; k++) t[m][k] = {flip(v[m][k].x), flip(v[m][k].y), flip(v[m][k].z), flip(v[m][k].w)};
  PAIRS(m, n) {
    Quad a = Transposed ? flip(p[n][m]) : p[m][n];
#pragma unroll
    for (int j = 0; j < 4; j++) mma(c[m][j], a, word(t[n][j / 2], j % 2 * 2), word(t[n][j / 2], j % 2 * 2 + 1));
  }
  halves(to, c);
}

// What a block keeps for its gradient. Normalized rows and queries, keys and values are
// cheaper to compute again than to store.
struct Block {
  BF *in, *context, *mid, *z, *out;
  uint32_t *on;  // bits of positive z
  float *r;
  Matrix w[4];  // qkv, out, up, down
};
struct Net8 {
  Block block[MaxDepth];
  int depth;
};
struct Warp {
  int lane, id;
  bool on;
  __device__ explicit Warp(int count)
      : lane(threadIdx.x % 32), id(blockIdx.x * Warps + threadIdx.x / 32), on(id < count) {}
};
__device__ inline const Quad *piece(const Matrix &w, int group, int from, int lane) {
  return w.p + (group * w.inputs + from) * 64 + lane;
}
template <bool Keep> __global__ void forward(int warps, Net8 net) {
  __shared__ Quad space[Warps][Tiles * 8 * 32];
  Warp t(warps);
  if (!t.on) return;
  Held x{space[threadIdx.x / 32] + t.lane};
#pragma unroll 1
  for (int layer = 0; layer < net.depth; layer++) {
    const Block &to = net.block[layer];
    Rows<D> in(to.in, t.id, t.lane), context(to.context, t.id, t.lane), mid(to.mid, t.id, t.lane), out(to.out, t.id, t.lane);
    Rows<2 * D> z(to.z, t.id, t.lane);
    float *note = to.r + size_t(t.id) * 12 * 32 + t.lane, r[Tiles][2];
    auto save = [&](int at) {
      if (Keep)
#pragma unroll
        for (int m = 0; m < Tiles; m++) note[(at + m * 2) * 32] = r[m][0], note[(at + m * 2 + 1) * 32] = r[m][1];
    };
    x.normalize(in, r);
    save(0);
#pragma unroll 1
    for (int h = 0; h < Heads; h++) {
      Half q, k, v;
      auto part = [&](Half &y, int i) {
        const Quad *w = piece(to.w[0], i * 4 + h, 0, t.lane);
        Sum c[Tiles][4] = {};
        product<8>(c, x, w);
        halves(y, c);
      };
      Mixer p;
      part(q, 0), part(k, 1);
      {
        Scores e;
        scores(e, q, k);
        softmax(e, p, t.lane);
      }
      part(v, 2);
      mix<false>(q, p, v);
#pragma unroll
      for (int m = 0; m < Tiles; m++)
#pragma unroll
        for (int i = 0; i < 2; i++) context.put(m, h * 2 + i, q[m][i]);
    }
    x.load(context);
#pragma unroll 1
    for (int g = 0; g < 4; g++) {
      const Quad *w = piece(to.w[1], g, 0, t.lane);
      Sum c[Tiles][4];
      Half old;
      load(old, in, g * 2);
      start(c, old);
      product<8>(c, x, w);
#pragma unroll
      for (int m = 0; m < Tiles; m++)
#pragma unroll
        for (int i = 0; i < 2; i++) mid.put(m, g * 2 + i, tile(c[m][i * 2], c[m][i * 2 + 1]));
    }
    uint32_t bits[Tiles];
    x.normalize(mid, r);
    save(6);
#pragma unroll 1
    for (int half = 0; half < 2; half++) {
      Quad hidden[Tiles][8];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int g = half * 4 + e;
        const Quad *w = piece(to.w[2], g, 0, t.lane);
        Sum c[Tiles][4] = {};
        product<8>(c, x, w);
#pragma unroll
        for (int m = 0; m < Tiles; m++) {
          bits[m] = e % 2 ? bits[m] : 0;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            Quad y = tile(c[m][i * 2], c[m][i * 2 + 1]);
#pragma unroll
            for (int n = 0; n < 4; n++) {
              uint32_t v = word(y, n);
              bool a = low(v) > 0, b = high(v) > 0;
              word(y, n) = v & ((a ? 0xffffu : 0) | (b ? 0xffff0000u : 0));
              bits[m] |= (a | b << 1) << ((e % 2 * 2 + i) * 8 + n * 2);
            }
            hidden[m][e * 2 + i] = y;
            if (Keep) z.put(m, g * 2 + i, y);
          }
          if (Keep && e % 2) to.on[(size_t(t.id) * 12 + m * 4 + g / 2) * 32 + t.lane] = bits[m];
        }
      }
#pragma unroll 1
      for (int g = 0; g < 4; g++) {
        const Quad *w = piece(to.w[3], g, half * 8, t.lane);
        Sum c[Tiles][4];
        Half old;
        load(old, half ? out : mid, g * 2);
        start(c, old);
        product<8>(c, [&](int m, int k) { return hidden[m][k]; }, w);
#pragma unroll
        for (int m = 0; m < Tiles; m++)
          out.put(m, g * 2, tile(c[m][0], c[m][1])), out.put(m, g * 2 + 1, tile(c[m][2], c[m][3]));
      }
    }
  }
}

// g is the gradient of the block's output. Those of qkv and hidden are stored times the
// factor of the normalization before them, so that they pair with rows before it.
struct Grads {
  BF *g, *hidden, *mid, *context, *qkv, *dx, *out;
  Matrix w[4];  // transposed, for qkv with the inputs in order of heads
};
struct Grads8 {
  Grads block[MaxDepth];
};
__global__ void backward(int warps, Net8 net, Grads8 grads) {
  __shared__ Quad space[Warps][Tiles * 8 * 32];
  Warp t(warps);
  if (!t.on) return;
  Held x{space[threadIdx.x / 32] + t.lane};
#pragma unroll 1
  for (int layer = net.depth - 1; layer >= 0; layer--) {
    const Block &from = net.block[layer];
    const Grads &to = grads.block[layer];
    Rows<D> grad(to.g, t.id, t.lane), mid(to.mid, t.id, t.lane), context(to.context, t.id, t.lane);
    Rows<D> dx(to.dx, t.id, t.lane), out(to.out, t.id, t.lane), in(from.in, t.id, t.lane), middle(from.mid, t.id, t.lane);
    Rows<2 * D> hidden(to.hidden, t.id, t.lane);
    Rows<3 * D> dqkv(to.qkv, t.id, t.lane);
    float ra[Tiles][2], rb[Tiles][2];
    {
      const float *note = from.r + size_t(t.id) * 12 * 32 + t.lane;
#pragma unroll
      for (int i = 0; i < 6; i++) ra[i / 2][i % 2] = note[i * 32], rb[i / 2][i % 2] = note[(6 + i) * 32];
    }
    x.load(grad);
#pragma unroll 1
    for (int half = 0; half < 2; half++) {
      Quad d[Tiles][8];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int g = half * 4 + e;
        const Quad *w = piece(to.w[3], g, 0, t.lane);
        Sum c[Tiles][4] = {};
        product<8>(c, x, w);
#pragma unroll
        for (int m = 0; m < Tiles; m++) {
          uint32_t bits = from.on[(size_t(t.id) * 12 + m * 4 + g / 2) * 32 + t.lane] >> e % 2 * 16;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            Quad y = times(tile(c[m][i * 2], c[m][i * 2 + 1]), rb[m]);
#pragma unroll
            for (int n = 0; n < 4; n++) {
              uint32_t b = bits >> (i * 8 + n * 2);
              word(y, n) &= (b & 1 ? 0xffffu : 0) | (b & 2 ? 0xffff0000u : 0);
            }
            d[m][e * 2 + i] = y;
            hidden.put(m, g * 2 + i, y);
          }
        }
      }
#pragma unroll 1
      for (int g = 0; g < 4; g++) {
        const Quad *w = piece(to.w[2], g, half * 8, t.lane);
        Sum c[Tiles][4] = {};
        if (half) {
          Half old;
          load(old, dx, g * 2);
          start(c, old);
        }
        product<8>(c, [&](int m, int k) { return d[m][k]; }, w);
#pragma unroll
        for (int m = 0; m < Tiles; m++)
          dx.put(m, g * 2, tile(c[m][0], c[m][1])), dx.put(m, g * 2 + 1, tile(c[m][2], c[m][3]));
      }
    }
    // x turns from the gradient of the output into that of the middle.
    through_norm([&](int m, int k) { return dx.get(m, k); }, [&](int m, int k) { return times(middle.get(m, k), rb[m]); }, x,
                 [&](int m, int k, const Quad &y) { mid.put(m, k, y), x(m, k) = y; });
#pragma unroll 1
    for (int g = 0; g < 4; g++) {
      const Quad *w = piece(to.w[1], g, 0, t.lane);
      Sum c[Tiles][4] = {};
      product<8>(c, x, w);
#pragma unroll
      for (int m = 0; m < Tiles; m++)
        context.put(m, g * 2, tile(c[m][0], c[m][1])), context.put(m, g * 2 + 1, tile(c[m][2], c[m][3]));
    }
    // x now sums the gradient of the normalized input. The input itself is read per head.
#pragma unroll 1
    for (int h = 0; h < Heads; h++) {
      Quad a[Tiles][8];
      Half q, k, v;
      auto part = [&](Half &y, int i) {
        const Quad *w = piece(from.w[0], i * 4 + h, 0, t.lane);
        Sum c[Tiles][4] = {};
        product<8>(c, [&](int m, int k) { return a[m][k]; }, w);
        halves(y, c);
      };
      Mixer p;
      load_scaled(a, in, ra);
      part(q, 0), part(k, 1);
      {
        Scores e;
        scores(e, q, k);
        softmax(e, p, t.lane);
      }
      part(v, 2);
      Quad d[Tiles][6];
      {
        Half g, y;
        auto keep = [&](int which) {
#pragma unroll
          for (int m = 0; m < Tiles; m++)
#pragma unroll
            for (int i = 0; i < 2; i++) {
              d[m][which * 2 + i] = times(y[m][i], ra[m]);
              dqkv.put(m, which * 8 + h * 2 + i, d[m][which * 2 + i]);
            }
        };
        load(g, context, h * 2);
        mix<true>(y, p, g);
        keep(2);
        {
          Scores e;
          scores(e, g, v);
#pragma unroll
          for (int m = 0; m < Tiles; m++) {
            float mean[2] = {};
            auto weight = [&](int n, int j, int i) {
              uint32_t x = word(p[m][n], j * 2 + i / 2);
              return i % 2 ? high(x) : low(x);
            };
            each(m, t.lane, [&](int n, int j, int i, int row, bool) {
              mean[row] += weight(n, j, i) * e[m][n][j].x[i];
            });
            mean[0] = quartet(mean[0]), mean[1] = quartet(mean[1]);
            each(m, t.lane, [&](int n, int j, int i, int row, bool) {
              e[m][n][j].x[i] = Scale * weight(n, j, i) * (e[m][n][j].x[i] - mean[row]);
            });
          }
          PAIRS(m, n) p[m][n] = tile(e[m][n][0], e[m][n][1]);
        }
        mix<false>(y, p, k);
        keep(0);
        mix<true>(y, p, q);
        keep(1);
      }
#pragma unroll 1
      for (int g = 0; g < 4; g++) {
        const Quad *w = piece(to.w[0], g, h * 6, t.lane);
        Sum c[Tiles][4] = {};
        if (h) {
#pragma unroll
          for (int m = 0; m < Tiles; m++)
            split(x(m, g * 2), c[m][0], c[m][1]), split(x(m, g * 2 + 1), c[m][2], c[m][3]);
        }
        product<6>(c, [&](int m, int k) { return d[m][k]; }, w);
#pragma unroll
        for (int m = 0; m < Tiles; m++)
          x(m, g * 2) = tile(c[m][0], c[m][1]), x(m, g * 2 + 1) = tile(c[m][2], c[m][3]);
      }
    }
    through_norm(x, [&](int m, int k) { return times(in.get(m, k), ra[m]); }, [&](int m, int k) { return mid.get(m, k); },
                   [&](int m, int k, const Quad &y) { out.put(m, k, y); });
  }
}

// Value of input column c of token k: 0-4 are colors, 5 is global. See tokens() and
// critic_tokens() in colors.py.
__device__ inline uint32_t input(const BF *obs, int k, int c) {
  int at = -1;
  bool one = k < 5 ? c == 96 : c == 118;
  if (c >= 128) {
    if (k < 5 && c < 164) at = View + k * 36 + c - 128;
  } else if (k < 5) {
    at = c < 84 ? k * 84 + c : c < 90 ? 423 + (c - 84) * 5 + k
         : c < 96 ? 471 + (c - 90) / 3 * 15 + k * 3 + (c - 90) % 3 : -1;
  } else {
    at = c < 97 ? -1 : c < 100 ? 420 + c - 97 : c < 118 ? 453 + c - 100 : -1;
  }
  uint32_t x = obs[max(at, 0)];  // loads without branches overlap
  return one ? 0x3f80 : at < 0 ? 0 : x;
}
template <int In>  // input columns: 128 or, for the critic, 176
__global__ void embed(int warps, int positions, const BF *obs, Matrix w, BF *x, BF *h) {
  Warp t(warps);
  if (!t.on) return;
  Rows<In> save(x, t.id, t.lane);
  Rows<D> to(h, t.id, t.lane);
  Quad a[Tiles][In / 16];
#pragma unroll
  for (int m = 0; m < Tiles; m++)
#pragma unroll
    for (int e = 0; e < In / 4; e++) {
      int row = m * 16 + t.lane / 4 + e % 2 * 8, c = e / 2 * 8 + t.lane % 4 * 2;
      int n = t.id * Seats + row / K;
      const BF *view = obs + size_t(min(n, positions - 1)) * (In == D ? View : CriticView);
      uint32_t v = input(view, row % K, c) | input(view, row % K, c + 1) << 16;
      v = n < positions ? v : 0;
      word(a[m][e / 4], e % 4) = v;
      if (e % 4 == 3) save.put(m, e / 4, a[m][e / 4]);
    }
#pragma unroll 1
  for (int g = 0; g < 4; g++) {
    Sum c[Tiles][4] = {};
    product(c, a, w, g, 0, t.lane);
#pragma unroll
    for (int m = 0; m < Tiles; m++)
      to.put(m, g * 2, tile(c[m][0], c[m][1])), to.put(m, g * 2 + 1, tile(c[m][2], c[m][3]));
  }
}
// Place of column c of a token's 256 outputs in the order that `Rows` uses.
__device__ inline size_t place(size_t token, int c) {
  int r = token % 48, lane = r % 8 * 4 + c % 8 / 2;
  return ((token / 48 * Tiles + r / 16) * (Out / 16) + c / 16) * 256 + lane * 8 + (c % 16 / 8 * 2 + r % 16 / 8) * 2 + c % 2;
}
// Final normalization and output columns. The critic has one, whose mean over the tokens is the value.
template <bool Critic>
__global__ void finish(int warps, int positions, const BF *h, Matrix w, BF *x, float *r, BF *out,
                       float *value) {
  Warp t(warps);
  if (!t.on) return;
  Rows<D> in((BF *)h, t.id, t.lane), save(x, t.id, t.lane);
  Quad a[Tiles][8];
  float f[Tiles][2];
  load(a, in);
  normalize(a, f);
#pragma unroll
  for (int m = 0; m < Tiles; m++) {
#pragma unroll
    for (int k = 0; k < 8; k++) save.put(m, k, a[m][k]);
    r[(size_t(t.id) * 6 + m * 2) * 32 + t.lane] = f[m][0];
    r[(size_t(t.id) * 6 + m * 2 + 1) * 32 + t.lane] = f[m][1];
  }
#pragma unroll 1
  for (int g = 0; g < (Critic ? 1 : Out / 32); g++) {
    Sum c[Tiles][4] = {};
    product(c, a, w, g, 0, t.lane);
    if (Critic) {
#pragma unroll 1
      for (int s = 0; s < Seats; s++) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < 6; i++) {
          int row = i / 2 * 16 + t.lane / 4 + i % 2 * 8;
          if (t.lane % 4 == 0 && row / K == s) sum += c[i / 2][0].x[i % 2 * 2];
        }
#pragma unroll
        for (int j = 4; j < 32; j *= 2) sum += __shfl_xor_sync(~0u, sum, j);
        if (t.lane == 0 && t.id * Seats + s < positions) value[t.id * Seats + s] = sum / K;
      }
    } else {
      Rows<Out> to(out, t.id, t.lane);
#pragma unroll
      for (int m = 0; m < Tiles; m++)
        to.put(m, g * 2, tile(c[m][0], c[m][1])), to.put(m, g * 2 + 1, tile(c[m][2], c[m][3]));
    }
  }
}
template <bool Critic>
__global__ void finish_backward(int warps, int positions, const float *g,
                                Matrix w, const BF *x, const float *r, BF *dout, BF *dx, BF *dh) {
  constexpr int N = Critic ? 32 : Out;
  Warp t(warps);
  if (!t.on) return;
  Rows<N> save(dout, t.id, t.lane);
  Rows<D> to(dx, t.id, t.lane), out(dh, t.id, t.lane), a((BF *)x, t.id, t.lane);
  if constexpr (Critic) {
    Quad y[Tiles][1];  // the other 16 columns are zero
#pragma unroll
    for (int m = 0; m < Tiles; m++) {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int n = t.id * Seats + (m * 16 + t.lane / 4 + e % 2 * 8) / K;
        bool on = e < 2 && t.lane % 4 == 0 && n < positions;
        word(y[m][0], e) = on ? join(g[n] / K, 0) : 0;
      }
      save.put(m, 0, y[m][0]), save.put(m, 1, Quad{});
    }
#pragma unroll 1
    for (int i = 0; i < 4; i++) {
      Sum c[Tiles][4] = {};
      product(c, y, w, i, 0, t.lane);
#pragma unroll
      for (int m = 0; m < Tiles; m++)
        to.put(m, i * 2, tile(c[m][0], c[m][1])), to.put(m, i * 2 + 1, tile(c[m][2], c[m][3]));
    }
  } else {
    __shared__ Quad space[Warps][Tiles * 8 * 32];
    Held y{space[threadIdx.x / 32] + t.lane};
    Sum c[4][Tiles][4] = {};
#pragma unroll 1
    for (int i = 0; i < 2; i++) {
      y.load(save, i * 8);
#pragma unroll
      for (int g = 0; g < 4; g++) product<8>(c[g], y, piece(w, g, i * 8, t.lane));
    }
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int m = 0; m < Tiles; m++)
        to.put(m, g * 2, tile(c[g][m][0], c[g][m][1])), to.put(m, g * 2 + 1, tile(c[g][m][2], c[g][m][3]));
  }
  float f[Tiles][2];
#pragma unroll
  for (int i = 0; i < 6; i++) f[i / 2][i % 2] = r[(size_t(t.id) * 6 + i) * 32 + t.lane];
  through_norm([&](int m, int k) { return times(to.get(m, k), f[m]); }, [&](int m, int k) { return a.get(m, k); }, [](int, int) { return Quad{}; },
               [&](int m, int k, const Quad &y) { out.put(m, k, y); });
}

// Weights to the order of `product`, from [inputs][outputs], or from the transpose of that.
struct Pack {
  const float *from;
  Quad *to;
  int inputs, outputs, first;  // first: words of all earlier matrices
  bool transposed, by_head;  // by_head: inputs q, k, v of head 0, then of head 1, ...
};
struct Packs {
  Pack job[2 + 4 * MaxDepth];
  int count, words;
};
__host__ __device__ constexpr int tiles(int n) { return (n + 15) / 16; }
constexpr int words(int inputs, int outputs) { return tiles(inputs) * ((outputs + 31) / 32) * 256; }
__global__ void pack(Packs all) {
  int i = blockIdx.x * 256 + threadIdx.x, j = 0;
  if (i >= all.words) return;
  while (j + 1 < all.count && i >= all.job[j + 1].first) j++;
  const Pack &w = all.job[j];
  i -= w.first;
  int inputs = tiles(w.inputs), group = i / (inputs * 256), tile = i / 256 % inputs, e = i % 256;
  int lane = e % 128 / 4, k = tile * 16 + e % 2 * 8 + lane % 4 * 2;
  if (w.by_head) k = k % 32 + (k / 32 % 3 * 4 + k / 96) * 32;
  int n = group * 32 + (e / 128 * 2 + e % 4 / 2) * 8 + lane / 4;
  auto at = [&](int k) {
    if (k >= w.inputs || n >= w.outputs) return 0.f;
    return w.transposed ? w.from[n * w.inputs + k] : w.from[k * w.outputs + n];
  };
  reinterpret_cast<uint32_t *>(w.to)[i] = join(at(k), at(k + 1));
}

// Weight gradients a^T g. Each warp of a crew sums 128 x 32 entries over one part of the
// rows. The crew reads every row once and shares it.
struct Outer {
  const BF *a, *g;
  int inputs, outputs;    // columns of a and g in tiles
  int rows, columns, at;  // shape and place of the gradient
  int skip;               // tiles of g before these columns, of `all`
  int all;
  int crew, warp, tile;   // its first warp in the crew and first tile in their buffer
};
struct Outers {
  static constexpr int Most = 3 + 5 * MaxDepth;
  Outer job[Most];
  int count, crews;
  int warps[Most], tiles[Most];  // in use, per crew
  void add(Outer o) {
    if ((o.inputs + 7) / 8 * (o.outputs / 2) > Crew || o.inputs + o.outputs > Shelf) {
      // Give the columns after the first 256 (or 128) to another crew.
      Outer rest = o;
      o.outputs = o.outputs > 16 ? 16 : 8;
      rest.outputs -= o.outputs, rest.skip += o.outputs;
      add(o), add(rest);
      return;
    }
    int need = (o.inputs + 7) / 8 * (o.outputs / 2), i = 0;
    while (i < crews && (warps[i] + need > Crew || tiles[i] + o.inputs + o.outputs > Shelf)) i++;
    if (i == crews) warps[i] = tiles[i] = 0, crews++;
    o.crew = i, o.warp = warps[i], o.tile = tiles[i];
    warps[i] += need, tiles[i] += o.inputs + o.outputs;
    job[count++] = o;
  }
  struct Task {
    int job, input, group;
  };
  __device__ Task find(int crew, int warp) const {
#pragma unroll 1
    for (int j = 0; j < count; j++) {
      int i = warp - job[j].warp, groups = job[j].outputs / 2;
      if (job[j].crew == crew && i >= 0 && i < (job[j].inputs + 7) / 8 * groups) return {j, i / groups * 8, i % groups};
    }
    return {-1, 0, 0};
  }
};
__global__ __launch_bounds__(Crew * 32) void outer(int warps, Outers all, float *partial) {
  __shared__ Quad buffer[2][Shelf * 32];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, crew = blockIdx.x % all.crews, part = blockIdx.x / all.crews;
  auto task = all.find(crew, warp);
  int first = (long long)warps * part / Parts * Tiles, last = (long long)warps * (part + 1) / Parts * Tiles;
  // Each warp brings up to four tiles, and transposes them on the way.
  const Quad *from[4];
  int stride[4];
  bool input[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    from[i] = nullptr, stride[i] = 0, input[i] = false;
    int tile = warp + i * Crew;
#pragma unroll 1
    for (int j = 0; j < all.count; j++) {
      const Outer &o = all.job[j];
      int k = tile - o.tile;
      if (o.crew != crew || k < 0 || k >= o.inputs + o.outputs) continue;
      input[i] = k < o.inputs;
      stride[i] = (input[i] ? o.inputs : o.all) * 32;
      from[i] = reinterpret_cast<const Quad *>(input[i] ? o.a : o.g) + size_t(first) * stride[i] +
                (input[i] ? k : k - o.inputs + o.skip) * 32 + lane;
    }
  }
  Quad next[2][4];  // rows for the next two steps
  auto load = [&](Quad (&to)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (from[i]) to[i] = *from[i], from[i] += stride[i];
  };
  const Outer &o = all.job[max(task.job, 0)];
  int tall = task.job < 0 ? 0 : min(8, o.inputs - task.input);
  int x = (o.tile + task.input) * 32 + lane, y = (o.tile + o.inputs + task.group * 2) * 32 + lane;
  Sum c[8][4] = {};
  if (first < last) load(next[0]);
  if (first + 1 < last) load(next[1]);
#pragma unroll 1
  for (int k = first; k < last; k++) {
    Quad *now = buffer[k % 2];
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (from[i]) {
        Quad q = next[0][i], f = {flip(q.x), flip(q.y), flip(q.z), flip(q.w)};
        if (input[i]) f = {f.x, f.z, f.y, f.w};
        now[(warp + i * Crew) * 32 + lane] = f;
        next[0][i] = next[1][i];
      }
    __syncthreads();
    if (k + 2 < last) load(next[1]);
    if (!tall) continue;
    Quad g[2] = {now[y], now[y + 32]};
#pragma unroll
    for (int m = 0; m < 8; m++) {
      if (m >= tall) break;
      Quad a = now[x + m * 32];
#pragma unroll
      for (int j = 0; j < 4; j++) mma(c[m][j], a, word(g[j / 2], j % 2 * 2), word(g[j / 2], j % 2 * 2 + 1));
    }
  }
  if (!tall) return;
  float4 *to = reinterpret_cast<float4 *>(partial) + (size_t(blockIdx.x) * Crew + warp) * 32 * 32 + lane;
#pragma unroll
  for (int m = 0; m < 32; m++) {
    const Sum &s = c[m / 4][m % 4];
    to[m * 32] = {s.x[0], s.x[1], s.x[2], s.x[3]};
  }
}
__global__ void reduce(Outers all, const float *partial, float *grads) {
  int r = blockIdx.x / 16, i = blockIdx.x % 16 * 256 + threadIdx.x;
  auto task = all.find(r / Crew, r % Crew);
  if (task.job < 0) return;
  const Outer &o = all.job[task.job];
  int m = i / 512, j = i / 128 % 4, lane = i / 4 % 32, e = i % 4;
  int row = (task.input + m) * 16 + lane / 4 + e / 2 * 8;
  int column = (o.skip * 16 + task.group * 32) + j * 8 + lane % 4 * 2 + e % 2;
  if (row >= o.rows || column >= o.columns) return;
  float s = 0;
#pragma unroll
  for (int p = 0; p < Parts; p++) s += partial[(size_t(p) * all.crews * Crew + r) * 4096 + i];
  grads[o.at + row * o.columns + column] = s;
}

// Cards of the hand in ascending order, from the first location channel of a view.
__device__ inline void find_hand(const BF *obs, int8_t (&held)[60], int8_t (&hand)[Hand], int t) {
  if (t < Hand) hand[t] = 0;
  if (t < 60) held[t] = obs[t * 7] != 0;
  __syncthreads();
  if (t < 60 && held[t]) {
    int slot = 0;
    for (int i = 0; i < t; i++) slot += held[i];
    if (slot < Hand) hand[slot] = t;
  }
  __syncthreads();
}
// A move scores its placement, its draw, their coupling, and a term for drawing from
// the pile of the placed card's own color.
__global__ void readout(const BF *obs, const BF *out, float *logits) {
  __shared__ int8_t held[60], hand[Hand];
  size_t n = blockIdx.x;
  int t = threadIdx.x;  // 96 threads
  find_hand(obs + n * View, held, hand, t);
  int card = hand[t / 12], draw = t % 6, color = card / 12;
  auto move = [&](int i) { return up(out[place(n * K + color, (card % 12 * 2 + t / 6 % 2) * Move + i)]); };
  auto target = [&](int i) { return up(out[place(n * K + (draw + 5) % 6, Draw + i)]); };
  float s = 0;
  for (int i = 0; i < Rank; i++) s += move(2 + i) * target(1 + i);
  s = s * Couple + move(0) + target(0);
  logits[n * 96 + t] = draw == color + 1 ? s + move(1) : s;
}
__global__ void readout_backward(const BF *obs, const BF *out, const float *grad, BF *dout) {
  __shared__ int8_t held[60], hand[Hand], slot[60];
  __shared__ float g[Hand][2][6], move[Hand][2][Rank], draw[6][Rank];
  size_t n = blockIdx.x;
  int t = threadIdx.x;
  find_hand(obs + n * View, held, hand, t);
  auto at = [&](int token, int c) { return place(n * K + token, c); };
  g[t / 12][t / 6 % 2][t % 6] = grad[n * 96 + t];
  if (t < 60) slot[t] = -1;
  if (t < 6 * Rank) draw[t / Rank][t % Rank] = up(out[at((t / Rank + 5) % 6, Draw + 1 + t % Rank)]);
  for (int i = t; i < Hand * 2 * Rank; i += 96) {
    int card = hand[i / (2 * Rank)], discard = i / Rank % 2;
    move[i / (2 * Rank)][discard][i % Rank] =
        up(out[at(card / 12, (card % 12 * 2 + discard) * Move + 2 + i % Rank)]);
  }
  __syncthreads();
  if (t < Hand) slot[hand[t]] = t;
  __syncthreads();
  for (int i = t; i < K * Out; i += 96) {
    int token = i / Out, j = i % Out;
    float s = 0;
    if (j >= Draw && j <= Draw + Rank) {
      int f = j - Draw, from = (token + 1) % 6;
      for (int m = 0; m < 2 * Hand; m++)
        s += g[m / 2][m % 2][from] * (f ? Couple * move[m / 2][m % 2][f - 1] : 1);
    } else if (j < Draw && token < 5) {
      int f = j % Move, m = slot[token * 12 + j / (2 * Move)], discard = j / Move % 2;
      if (m >= 0 && f == 1) s = g[m][discard][token + 1];
      if (m >= 0 && f != 1)
        for (int d = 0; d < 6; d++) s += g[m][discard][d] * (f ? Couple * draw[d][f - 2] : 1);
    }
    dout[at(token, j)] = join(s, 0);
  }
}

// Shapes and places of everything, shared by both directions.
struct Net {
  bool critic;
  int depth, positions, warps, in, out;  // out: 256 columns or 1 value
  int weights() const { return in * D + D * out + depth * 8 * D * D; }
  // Embedding, head, then qkv, out, up and down of each block.
  void shape(int i, int &rows, int &columns, int &at) const {
    int r[] = {D, D, D, 2 * D}, c[] = {3 * D, D, 2 * D, D}, o[] = {0, 3, 4, 6}, j = (i - 2) % 4;
    if (i == 0) rows = in, columns = D, at = 0;
    if (i == 1) rows = D, columns = out, at = in * D;
    if (i > 1) rows = r[j], columns = c[j], at = in * D + D * out + ((i - 2) / 4 * 8 + o[j]) * D * D;
  }
};
struct Arena {
  char *base;
  size_t used = 0;
  template <class T> T *take(size_t count) {
    T *p = reinterpret_cast<T *>(base + used);
    used += (count * sizeof(T) + 511) / 512 * 512;
    return p;
  }
  BF *rows(const Net &n, int columns) { return take<BF>(size_t(n.warps) * 48 * columns); }
};
struct State {  // of a forward pass
  Matrix embed, head;
  Net8 net{};
  BF *x, *first, *last, *normal, *out;
  float *r;
  State(const Net &n, Arena &a, bool keep) {
    auto matrix = [&](int i) {
      int rows, columns, at;
      n.shape(i, rows, columns, at);
      return Matrix{a.take<Quad>(words(rows, columns) / 4), tiles(rows)};
    };
    embed = matrix(0), head = matrix(1);
    x = a.rows(n, tiles(n.in) * 16);
    first = last = a.rows(n, D);
    net.depth = n.depth;
    for (int i = 0; i < n.depth; i++) {
      Block &b = net.block[i];
      if (i == 0 || keep) {
        b.mid = a.rows(n, D), b.context = a.rows(n, D), b.z = a.rows(n, 2 * D);
        if (keep) {
          b.out = a.rows(n, D);
          b.on = a.take<uint32_t>(size_t(n.warps) * 12 * 32), b.r = a.take<float>(size_t(n.warps) * 12 * 32);
        } else {
          b.out = last;  // a warp reads its old rows before it writes the new ones
        }
      } else {
        b = net.block[0];
      }
      for (int j = 0; j < 4; j++) b.w[j] = matrix(2 + i * 4 + j);
      b.in = last;
      last = b.out;
    }
    normal = a.rows(n, D);
    r = a.take<float>(size_t(n.warps) * 6 * 32);
    out = n.critic ? nullptr : a.rows(n, Out);
  }
};
Packs packs(const Net &n, const State &s, const float *weights) {
  Packs all{};
  for (int i = 0; i < 2 + 4 * n.depth; i++) {
    int rows, columns, at;
    n.shape(i, rows, columns, at);
    Matrix w = i == 0 ? s.embed : i == 1 ? s.head : s.net.block[(i - 2) / 4].w[(i - 2) % 4];
    all.job[all.count++] = {weights + at, const_cast<Quad *>(w.p), rows, columns, all.words, false, false};
    all.words += words(rows, columns);
  }
  return all;
}

using Stream = ffi::PlatformStream<cudaStream_t>;
using F1 = ffi::Buffer<ffi::DataType::F32, 1>;
using F2 = ffi::Buffer<ffi::DataType::F32, 2>;
using B1 = ffi::Buffer<ffi::DataType::BF16, 1>;
using B2 = ffi::Buffer<ffi::DataType::BF16, 2>;
constexpr int groups(int n, int per) { return (n + per - 1) / per; }
bool make(Net &n, B2 obs, F1 weights, bool critic, int depth) {
  n.critic = critic, n.depth = depth, n.positions = obs.dimensions()[0];
  n.warps = groups(n.positions, Seats), n.in = critic ? 164 : 128, n.out = critic ? 1 : Out;
  return depth >= 0 && depth <= MaxDepth && obs.dimensions()[1] == (critic ? CriticView : View) &&
         weights.dimensions()[0] == n.weights();
}
ffi::Error wrong() { return ffi::Error::InvalidArgument("color transformer shapes"); }
ffi::Error check() {
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(e));
}

// result: logits [b, 96] or values [b, 1]. saved: work space, kept for the gradient.
ffi::Error Forward(cudaStream_t s, B2 obs, F1 weights, ffi::Result<F2> result,
                   ffi::Result<B1> saved, bool critic, bool keep, int32_t depth) {
  Net n;
  if (!make(n, obs, weights, critic, depth)) return wrong();
  Arena arena{reinterpret_cast<char *>(saved->typed_data())};
  State to(n, arena, keep);
  if (arena.used != saved->size_bytes()) return wrong();
  auto view = reinterpret_cast<const BF *>(obs.typed_data());
  float *y = result->typed_data();
  Packs all = packs(n, to, weights.typed_data());
  int count = groups(n.warps, Warps);
  pack<<<groups(all.words, 256), 256, 0, s>>>(all);
  if (critic) embed<176><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, view, to.embed, to.x, to.first);
  else embed<128><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, view, to.embed, to.x, to.first);
  if (depth && keep) forward<true><<<count, Warps * 32, 0, s>>>(n.warps, to.net);
  if (depth && !keep) forward<false><<<count, Warps * 32, 0, s>>>(n.warps, to.net);
  if (critic) {
    finish<true><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, to.last, to.head, to.normal, to.r, nullptr, y);
  } else {
    finish<false><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, to.last, to.head, to.normal, to.r, to.out, nullptr);
    readout<<<n.positions, 96, 0, s>>>(view, to.out, y);
  }
  return check();
}
struct Work {  // of a backward pass
  Packs packs{};
  Outers sums{};
  Grads8 to{};
  Matrix head;
  BF *dout, *dx, *top;
  float *partial;
  Work(const Net &n, const State &from, const float *weights, Arena &arena) {
    int wide = n.critic ? 32 : Out;
    auto transposed = [&](int i) {
      int rows, columns, at;
      n.shape(i, rows, columns, at);
      Quad *p = arena.take<Quad>(words(columns, rows) / 4);
      packs.job[packs.count++] = {weights + at, p, columns, rows, packs.words, true, i > 1 && (i - 2) % 4 == 0};
      packs.words += words(columns, rows);
      return Matrix{p, tiles(columns)};
    };
    auto product = [&](int i, const BF *a, const BF *g) {
      int rows, columns, at;
      n.shape(i, rows, columns, at);
      sums.add({a, g, tiles(rows), i == 1 ? wide / 16 : tiles(columns), rows, columns, at, 0, i == 1 ? wide / 16 : tiles(columns)});
    };
    head = transposed(1);
    dout = arena.rows(n, wide);
    dx = arena.rows(n, D);
    BF *g = top = arena.rows(n, D);
    for (int i = n.depth - 1; i >= 0; i--) {
      Grads &b = to.block[i];
      for (int j = 0; j < 4; j++) b.w[j] = transposed(2 + i * 4 + j);
      b.g = g, b.dx = dx, b.hidden = arena.rows(n, 2 * D), b.mid = arena.rows(n, D);
      b.context = arena.rows(n, D), b.qkv = arena.rows(n, 3 * D), b.out = g = arena.rows(n, D);
      product(2 + i * 4, from.net.block[i].in, b.qkv);
    }
    for (int i = n.depth - 1; i >= 0; i--) {
      const Block &a = from.net.block[i];
      const Grads &b = to.block[i];
      product(4 + i * 4, a.mid, b.hidden), product(3 + i * 4, a.context, b.mid), product(5 + i * 4, a.z, b.g);
    }
    product(0, from.x, g), product(1, from.normal, dout);
    partial = arena.take<float>(size_t(sums.crews) * Crew * Parts * 4096);
  }
};
ffi::Error Backward(cudaStream_t s, B2 obs, F1 weights, B1 saved, F2 grad, ffi::Result<F1> grads,
                    ffi::Result<B1> work, bool critic, int32_t depth) {
  Net n;
  if (!make(n, obs, weights, critic, depth)) return wrong();
  Arena old{reinterpret_cast<char *>(saved.typed_data())}, arena{reinterpret_cast<char *>(work->typed_data())};
  State from(n, old, true);
  auto view = reinterpret_cast<const BF *>(obs.typed_data());
  int count = groups(n.warps, Warps);
  Work w(n, from, weights.typed_data(), arena);
  if (arena.used != work->size_bytes() || grads->dimensions()[0] != n.weights()) return wrong();
  pack<<<groups(w.packs.words, 256), 256, 0, s>>>(w.packs);
  if (critic) {
    finish_backward<true><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, grad.typed_data(), w.head, from.normal, from.r, w.dout, w.dx, w.top);
  } else {
    if (n.positions % Seats) cudaMemsetAsync(w.dout, 0, size_t(n.warps) * 48 * Out * 2, s);
    readout_backward<<<n.positions, 96, 0, s>>>(view, from.out, grad.typed_data(), w.dout);
    finish_backward<false><<<count, Warps * 32, 0, s>>>(n.warps, n.positions, nullptr, w.head, from.normal, from.r, w.dout, w.dx, w.top);
  }
  if (depth) backward<<<count, Warps * 32, 0, s>>>(n.warps, from.net, w.to);
  outer<<<w.sums.crews * Parts, Crew * 32, 0, s>>>(n.warps, w.sums, w.partial);
  reduce<<<w.sums.crews * Crew * 16, 256, 0, s>>>(w.sums, w.partial, grads->typed_data());
  return check();
}
// Bytes of `saved` and `work`, so that Python need not repeat the arithmetic.
extern "C" int64_t color_bytes(int positions, bool critic, bool keep, int depth) {
  Net n{critic, depth, positions, groups(positions, Seats), critic ? 164 : 128, critic ? 1 : Out};
  Arena a{nullptr};
  State s(n, a, keep);
  return a.used;
}
extern "C" int64_t color_work_bytes(int positions, bool critic, int depth) {
  Net n{critic, depth, positions, groups(positions, Seats), critic ? 164 : 128, critic ? 1 : Out};
  Arena a{nullptr};
  State from(n, a, true);
  Arena b{nullptr};
  Work w(n, from, nullptr, b);
  return b.used;
}

#define ATTRS Attr<bool>("critic")
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_forward, Forward,
                              ffi::Ffi::Bind().Ctx<Stream>().Arg<B2>().Arg<F1>().Ret<F2>().Ret<B1>()
                                  .ATTRS.Attr<bool>("keep").Attr<int32_t>("depth"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_backward, Backward,
                              ffi::Ffi::Bind().Ctx<Stream>().Arg<B2>().Arg<F1>().Arg<B1>().Arg<F2>()
                                  .Ret<F1>().Ret<B1>().ATTRS.Attr<int32_t>("depth"));
