// Card attention for src/lost_cities_jax/bidi.py as one kernel per direction.
// XLA otherwise splits it into a dozen kernels that mostly rearrange memory.
//
// Positions have 61 tokens of 4 heads by 16 channels. Inputs, outputs and saved
// attention weights are BF16; sums are FP32.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using BF = uint16_t;
constexpr int K = 61, C = 16, W = 64, D = 64;  // tokens, head width, threads, token width
constexpr int Hand = 8;

__device__ inline float up(BF x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline BF down(float x) {  // round to nearest even
  uint32_t u = __float_as_uint(x);
  return (u + 0x7fff + (u >> 16 & 1)) >> 16;
}

// Keys and values. The first block shares a table of 420 projected card tokens
// and adds one global token per position. Later blocks have a row per token.
struct Tokens {
  const BF *table, *global;  // [420, 2, D] and [n, 2, D], or null and [n, K, 2, D]
  const int8_t *location;    // [n, 60]
  __device__ const BF *row(int n, int k) const {
    if (!table) return global + (n * K + k) * 2 * D;
    return k < K - 1 ? table + (k * 7 + location[n * (K - 1) + k]) * 2 * D : global + n * 2 * D;
  }
};

// Two BF16 products summed into FP32 by one instruction.
using Pair = __bf16 __attribute__((ext_vector_type(2)));
__device__ inline float dot(const BF *a, const BF *b, int pairs) {
  float s = 0;
  for (int i = 0; i < pairs; i++)
    s = __builtin_amdgcn_fdot2_f32_bf16(((const Pair *)a)[i], ((const Pair *)b)[i], s, false);
  return s;
}

// One head of a token, moved as two 128-bit words instead of 16 short ones.
union Row {
  uint4 wide[2];
  Pair pair[C / 2];
  uint32_t word[C / 2];
};
__device__ inline BF half(const Row &r, int c) { return r.word[c / 2] >> (c % 2 * 16); }
__device__ inline Row load(const BF *p) {
  Row r;
  r.wide[0] = ((const uint4 *)p)[0];
  r.wide[1] = ((const uint4 *)p)[1];
  return r;
}
__device__ inline void store(BF *p, const Row &r) {
  ((uint4 *)p)[0] = r.wide[0];
  ((uint4 *)p)[1] = r.wide[1];
}

// The same over long rows, starting at a different 16-byte chunk in each thread.
// Rows span all 32 banks of work group memory, so threads that walked different
// rows in step would all wait for one bank.
__device__ inline float spread(const BF *a, const BF *b, int pairs, int t) {
  float s = 0;
  int chunks = pairs / 4;
  for (int j = 0; j < chunks; j++) {
    int at = (j + t) % chunks * 8;
    s += dot(a + at, b + at, 4);
  }
  return s;
}

// Each thread answers one query of one head by itself, then in the backward pass
// collects the gradient of one key. Attention weights are never stored: they are
// recomputed from three numbers per query. Large tables in work group memory would
// limit how many groups run at once, and waiting for memory would then dominate.
// All threads of a group read the same key at once, so keys arrive as scalars.
struct Query {
  float top, scale, mean;  // largest score, 1 / sum of exponentials, mean of g . value
};

__device__ inline float score(const Row &q, const Row &key) {
  return .25f * dot((const BF *)q.word, (const BF *)key.word, C / 2);
}
__device__ inline float largest(const Row &q, const Tokens &tokens, int n, int h) {
  float top = -INFINITY;
#pragma clang loop unroll_count(8)
  for (int k = 0; k < K; k++) top = fmaxf(top, score(q, load(tokens.row(n, k) + h * C)));
  return top;
}
__device__ inline Row rounded(const float (&x)[C]) {
  Row r;
#pragma unroll
  for (int c = 0; c < C; c += 2) r.word[c / 2] = down(x[c]) | uint32_t(down(x[c + 1])) << 16;
  return r;
}

__global__ void attend_all(const BF *q, Tokens tokens, BF *out) {
  int n = blockIdx.x / 4, h = blockIdx.x % 4, i = threadIdx.x;
  if (i >= K) return;
  int at = (n * K + i) * D + h * C;
  Row query = load(q + at);
  float top = largest(query, tokens, n, h), total = 0, sum[C] = {};
#pragma clang loop unroll_count(8)
  for (int k = 0; k < K; k++) {
    const BF *row = tokens.row(n, k) + h * C;
    Row key = load(row), value = load(row + D);
    float e = __expf(score(query, key) - top);
    total += e;
#pragma unroll
    for (int c = 0; c < C; c++) sum[c] += e * up(half(value, c));
  }
  float scale = 1 / total;
#pragma unroll
  for (int c = 0; c < C; c++) sum[c] *= scale;
  store(out + at, rounded(sum));
}

// For table tokens dkv is [60, n, 2, D], so each card's rows are contiguous when
// they are summed into the table, and dglobal is [n, 2, D]. Later blocks write
// [n, K, 2, D] to dkv.
__global__ void attend_all_backward(int count, const BF *q, Tokens tokens, const BF *grad, BF *dq, BF *dkv,
                         BF *dglobal) {
  __shared__ Query shared[K];
  int n = blockIdx.x / 4, h = blockIdx.x % 4, i = threadIdx.x;
  if (i < K) {
    int at = (n * K + i) * D + h * C;
    Row query = load(q + at), g = load(grad + at);
    float top = largest(query, tokens, n, h), total = 0, mean = 0, plain[C] = {}, along[C] = {};
#pragma clang loop unroll(disable)
    for (int k = 0; k < K; k++) {
      const BF *row = tokens.row(n, k) + h * C;
      Row key = load(row), value = load(row + D);
      float e = __expf(score(query, key) - top);
      float a = e * dot((const BF *)g.word, (const BF *)value.word, C / 2);
      total += e;
      mean += a;
#pragma unroll
      for (int c = 0; c < C; c++) {
        float x = up(half(key, c));
        plain[c] += e * x;
        along[c] += a * x;
      }
    }
    float scale = 1 / total;
    mean *= scale;
    shared[i] = {top, scale, mean};
#pragma unroll
    for (int c = 0; c < C; c++) along[c] = .25f * scale * (along[c] - mean * plain[c]);
    store(dq + at, rounded(along));
  }
  __syncthreads();
  int k = threadIdx.x;
  if (k >= K) return;
  const BF *row = tokens.row(n, k) + h * C;
  Row key = load(row), value = load(row + D);
  float dk[C] = {}, dv[C] = {};
#pragma clang loop unroll(disable)
  for (int j = 0; j < K; j++) {
    int at = (n * K + j) * D + h * C;
    Row query = load(q + at), g = load(grad + at);
    Query s = shared[j];
    float p = s.scale * __expf(score(query, key) - s.top);
    float d = .25f * p * (dot((const BF *)g.word, (const BF *)value.word, C / 2) - s.mean);
#pragma unroll
    for (int c = 0; c < C; c++) {
      dk[c] += d * up(half(query, c));
      dv[c] += p * up(half(g, c));
    }
  }
  BF *to = !tokens.table ? dkv + (n * K + k) * 2 * D
           : k < K - 1   ? dkv + (k * count + n) * 2 * D
                         : dglobal + n * 2 * D;
  store(to + h * C, rounded(dk));
  store(to + D + h * C, rounded(dv));
}

// The rest of a block works on each token alone, so each thread keeps one token in
// registers. Weights are the same for all threads and arrive as scalars.
struct Wide {  // one token of width D
  uint32_t word[D / 2];
  __device__ BF at(int c) const { return word[c / 2] >> (c % 2 * 16); }
};
__device__ inline Wide fetch(const BF *p) {
  Wide r;
#pragma unroll
  for (int j = 0; j < D / 8; j++) ((uint4 *)r.word)[j] = ((const uint4 *)p)[j];
  return r;
}
__device__ inline void put(BF *p, const Wide &r) {
#pragma unroll
  for (int j = 0; j < D / 8; j++) ((uint4 *)p)[j] = ((const uint4 *)r.word)[j];
}
__device__ inline float dot(const Wide &a, const BF *w) {
  float s = 0;
#pragma unroll
  for (int j = 0; j < D / 2; j++)
    s = __builtin_amdgcn_fdot2_f32_bf16(((const Pair *)a.word)[j], ((const Pair *)w)[j], s, false);
  return s;
}
template <class F> __device__ inline Wide make(F f) {
  Wide r;
#pragma unroll
  for (int c = 0; c < D; c += 2) r.word[c / 2] = down(f(c)) | uint32_t(down(f(c + 1))) << 16;
  return r;
}
// x[c] + f(c) for every channel. Registers cannot be indexed by a loop counter, so
// the row moves up one word per step: inputs leave at the front, results enter behind.
template <class F> __device__ inline Wide advance(Wide x, F f) {
#pragma clang loop unroll(disable)
  for (int c = 0; c < D; c += 2) {
    uint32_t next = down(up(x.at(0)) + f(c)) | uint32_t(down(up(x.at(1)) + f(c + 1))) << 16;
#pragma unroll
    for (int j = 0; j < D / 2 - 1; j++) x.word[j] = x.word[j + 1];
    x.word[D / 2 - 1] = next;
  }
  return x;
}
// x + a times the matrix whose row c holds the weights of output c.
__device__ inline Wide affine(const Wide &x, const Wide &a, const BF *w) {
  return advance(x, [&](int c) { return dot(a, w + c * D); });
}
__device__ inline float inverse_rms(const Wide &v) {
  return 1 / sqrtf(dot(v, (const BF *)v.word) / D + 1e-5f);
}
__device__ inline Wide scaled(const Wide &v, float r) {
  return make([&](int c) { return up(v.at(c)) * r; });
}
// g plus the gradient of normalize(v) with respect to v for the output gradient dy.
__device__ inline Wide through_norm(const Wide &g, const Wide &v, float r, const Wide &dy) {
  float along = dot(v, (const BF *)dy.word) * r * r * r / D;
  return make([&](int c) { return up(g.at(c)) + r * up(dy.at(c)) - along * up(v.at(c)); });
}
__device__ inline Wide positive(const Wide &v) {
  return make([&](int c) { return fmaxf(0, up(v.at(c))); });
}

// Normalized input times the query, key and value weights.
__global__ void project(int rows, const BF *in, const BF *qkv, BF *q, BF *kv) {
  int r = blockIdx.x * W + threadIdx.x;
  if (r >= rows) return;
  Wide a = fetch(in + r * D);
  a = scaled(a, inverse_rms(a));
  put(q + r * D, affine({}, a, qkv));
  put(kv + r * 2 * D, affine({}, a, qkv + D * D));
  put(kv + r * 2 * D + D, affine({}, a, qkv + 2 * D * D));
}
// qkv_t has a row of 3D weights per input channel. a is the normalized input.
__global__ void project_backward(int rows, const BF *in, const BF *qkv_t, const BF *dq,
                                 const BF *dkv, BF *a, BF *dh) {
  int r = blockIdx.x * W + threadIdx.x;
  if (r >= rows) return;
  float scale;
  {
    Wide h = fetch(in + r * D);
    scale = inverse_rms(h);
    put(a + r * D, scaled(h, scale));
  }
  Wide q = fetch(dq + r * D), k = fetch(dkv + r * 2 * D), v = fetch(dkv + r * 2 * D + D);
  Wide da = advance({}, [&](int c) {
    const BF *w = qkv_t + c * 3 * D;
    return dot(q, w) + dot(k, w + D) + dot(v, w + 2 * D);
  });
  put(dh + r * D, through_norm({}, fetch(in + r * D), scale, da));
}

// Everything after attention: h += context out, h += relu(norm(h) up) down.
struct Mixing {
  const BF *out, *up, *down, *out_t, *up_t, *down_t;
};
__global__ void mix(int rows, const BF *in, const BF *context, Mixing net, BF *to) {
  int r = blockIdx.x * W + threadIdx.x;
  if (r >= rows) return;
  Wide h = affine(fetch(in + r * D), fetch(context + r * D), net.out);
  Wide z = positive(affine({}, scaled(h, inverse_rms(h)), net.up));
  put(to + r * D, affine(h, z, net.down));
}
// Besides the gradients of h and context, returns the rows whose products are the
// weight gradients: context and dh for out, b and hidden for up, z and grad for down.
__global__ void mix_backward(int rows, const BF *in, const BF *context, Mixing net, const BF *grad,
                             BF *dh, BF *dcontext, BF *b, BF *hidden, BF *z) {
  int r = blockIdx.x * W + threadIdx.x;
  if (r >= rows) return;
  Wide h = affine(fetch(in + r * D), fetch(context + r * D), net.out);
  float scale = inverse_rms(h);
  Wide x = scaled(h, scale);
  put(b + r * D, x);
  x = positive(affine({}, x, net.up));
  put(z + r * D, x);
  Wide g = fetch(grad + r * D), dz = affine({}, g, net.down_t);
  dz = make([&](int c) { return up(x.at(c)) > 0 ? up(dz.at(c)) : 0; });
  put(hidden + r * D, dz);
  g = through_norm(g, h, scale, affine({}, dz, net.up_t));
  put(dh + r * D, g);
  put(dcontext + r * D, affine({}, g, net.out_t));
}

// a^T b over a share of the rows, FP32. Thread i accumulates row i of the result, two
// input rows per step. The rows of b are the same for all threads and stay scalar.
__global__ void outer(int rows, int share, int width, const BF *a, const BF *b, float *to) {
  int i = threadIdx.x, part = blockIdx.x / width, column = blockIdx.x % width * D;
  float sum[D] = {};
  int end = min(rows, (part + 1) * share);
#pragma clang loop unroll(disable)
  for (int r = part * share; r < end; r += 2) {
    bool both = r + 1 < end;
    uint32_t x = a[r * D + i] | (both ? uint32_t(a[(r + 1) * D + i]) << 16 : 0);
    Wide y0 = fetch(b + r * width * D + column), y1{};
    if (both) y1 = fetch(b + (r + 1) * width * D + column);
#pragma unroll
    for (int c = 0; c < D; c++) {
      uint32_t y = y0.at(c) | uint32_t(y1.at(c)) << 16;
      sum[c] = __builtin_amdgcn_fdot2_f32_bf16(*(Pair *)&x, *(Pair *)&y, sum[c], false);
    }
  }
  float *row = to + (part * D + i) * width * D + column;
#pragma unroll
  for (int c = 0; c < D; c += 4) *(float4 *)(row + c) = {sum[c], sum[c + 1], sum[c + 2], sum[c + 3]};
}

// Sum or maximum of each row of p over the W threads, in part[row][0..7].
template <int Q, class F>
__device__ void reduce(float (&part)[Q][8], F value, int t) {
  for (int i = t; i < Q * 8; i += blockDim.x) {
    int row = i / 8, at = i % 8 * 8;
    float s = value(row, at + row % 8);
    for (int j = 1; j < 8; j++) s = value.join(s, value(row, at + (j + row) % 8));
    part[row][i % 8] = s;
  }
}
struct Max {
  const float (*p)[W];
  __device__ float operator()(int i, int j) const { return p[i][j]; }
  __device__ static float join(float a, float b) { return fmaxf(a, b); }
};
struct Sum : Max {
  __device__ static float join(float a, float b) { return a + b; }
};

// Attention from the 8 hand cards alone. With so few queries it is faster to give
// each key a thread and to reduce over threads in work group memory.
// Weights are saved as [n, 4, Hand, W] BF16 with zeros past the last key.
__global__ void attend_hand(const BF *q, Tokens tokens, BF *out, BF *weights) {
  __shared__ alignas(16) BF v[C][W], p[Hand][W];
  __shared__ float s[Hand][W], part[Hand][8];
  int n = blockIdx.x / 4, h = blockIdx.x % 4, t = threadIdx.x;
  Row key{}, value{};
  const BF *row = t < K ? tokens.row(n, t) + h * C : nullptr;
  if (row) key = load(row), value = load(row + D);
  for (int c = 0; c < C; c++) v[c][t] = half(value, c);
  __syncthreads();
  for (int i = 0; i < Hand; i++) {
    Row query = load(q + (n * Hand + i) * D + h * C);
    s[i][t] = row ? .25f * dot((const BF *)query.word, (const BF *)key.word, C / 2) : -INFINITY;
  }
  __syncthreads();
  reduce<Hand>(part, Max{s}, t);
  __syncthreads();
  for (int i = 0; i < Hand; i++) {
    float m = part[i][0];
    for (int j = 1; j < 8; j++) m = fmaxf(m, part[i][j]);
    s[i][t] = expf(s[i][t] - m);
  }
  __syncthreads();
  reduce<Hand>(part, Sum{s}, t);
  __syncthreads();
  for (int i = 0; i < Hand; i++) {
    float sum = 0;
    for (int j = 0; j < 8; j++) sum += part[i][j];
    BF x = down(s[i][t] / sum);
    p[i][t] = x;
    weights[(blockIdx.x * Hand + i) * W + t] = x;
  }
  __syncthreads();
  for (int i = t; i < Hand * C; i += W)
    out[(n * Hand + i / C) * D + h * C + i % C] = down(spread(p[i / C], v[i % C], W / 2, t));
}

__global__ void attend_hand_backward(int count, const BF *q, Tokens tokens, const BF *weights, const BF *grad,
                         BF *dq, BF *dkv, BF *dglobal) {
  __shared__ alignas(16) BF qt[C][Hand], gt[C][Hand], k[C][W], ds[Hand][W];
  __shared__ float s[Hand][W], part[Hand][8];
  int n = blockIdx.x / 4, h = blockIdx.x % 4, t = threadIdx.x;
  for (int i = t; i < Hand * C; i += W) {
    int r = i / C, c = i % C, at = (n * Hand + r) * D + h * C + c;
    BF x = grad[at];
    gt[c][r] = x;
    qt[c][r] = q[at];
  }
  Row key{}, value{};
  alignas(4) BF p[Hand], d[Hand];
  const BF *row = t < K ? tokens.row(n, t) + h * C : nullptr;
  if (row) key = load(row), value = load(row + D);
  for (int c = 0; c < C; c++) k[c][t] = half(key, c);
  for (int i = 0; i < Hand; i++) p[i] = weights[(blockIdx.x * Hand + i) * W + t];
  __syncthreads();
  float a[Hand];
  for (int i = 0; i < Hand; i++) {
    Row g = load(grad + (n * Hand + i) * D + h * C);
    a[i] = dot((const BF *)g.word, (const BF *)value.word, C / 2);
    s[i][t] = a[i] * up(p[i]);
  }
  __syncthreads();
  reduce<Hand>(part, Sum{s}, t);
  __syncthreads();
  for (int i = 0; i < Hand; i++) {
    float mean = 0;
    for (int j = 0; j < 8; j++) mean += part[i][j];
    ds[i][t] = d[i] = down(.25f * up(p[i]) * (a[i] - mean));
  }
  __syncthreads();
  for (int i = t; i < Hand * C; i += W)
    dq[(n * Hand + i / C) * D + h * C + i % C] = down(spread(ds[i / C], k[i % C], W / 2, t));
  if (!row) return;
  BF *to = !tokens.table ? dkv + (n * K + t) * 2 * D
           : t < K - 1   ? dkv + (t * count + n) * 2 * D
                         : dglobal + n * 2 * D;
  to += h * C;
  Row dk, dv;
  for (int c = 0; c < C; c += 2) {
    dk.word[c / 2] = down(dot(d, qt[c], Hand / 2)) | uint32_t(down(dot(d, qt[c + 1], Hand / 2))) << 16;
    dv.word[c / 2] = down(dot(p, gt[c], Hand / 2)) | uint32_t(down(dot(p, gt[c + 1], Hand / 2))) << 16;
  }
  store(to, dk);
  store(to + D, dv);
}

// The whole one-block actor for rollouts, where launching sixteen kernels per ply
// costs more than the arithmetic. One group plays one position. Weight matrices
// arrive transposed, [outputs, inputs], so every product is a contiguous dot.
constexpr int Heads = D / C, Group = 256;
struct Policy {
  const BF *hand;    // [60, D] embedding of each card when held
  const BF *tokens;  // [420, 3, D] queries, keys and values
  const BF *globals, *qkv, *out, *up, *down, *head;
  int norm;
};

__global__ void policy(const int8_t *location, const BF *features, Policy net, float *logits) {
  __shared__ int8_t loc[60], held[Hand];
  __shared__ alignas(16) BF g[D], gt[3 * D], v[D][W], p[Heads * Hand][W];
  __shared__ alignas(16) BF x[Hand][D], y[Hand][D], z[Hand][D];
  __shared__ float s[Heads * Hand][W], part[Heads * Hand][8];
  int n = blockIdx.x, t = threadIdx.x;

  // Shared normalization of rows of a: into b, dividing by the root mean square.
  auto normalize = [&](BF(*a)[D], BF(*b)[D], int rows) {
    for (int i = t; i < rows * 8; i += Group) {
      float sum = 0;
      for (int c = i % 8 * 8; c < i % 8 * 8 + 8; c++) sum += up(a[i / 8][c]) * up(a[i / 8][c]);
      part[i / 8][i % 8] = sum;
    }
    __syncthreads();
    for (int i = t; i < rows * D; i += Group) {
      float sum = 0;
      for (int j = 0; j < 8; j++) sum += part[i / D][j];
      b[i / D][i % D] = down(up(a[i / D][i % D]) * (1 / sqrtf(sum / D + 1e-5f)));
    }
    __syncthreads();
  };

  if (t < 60) loc[t] = location[n * 60 + t];
  if (t < D) {
    float sum = 0;
    for (int i = 0; i < 6; i++) sum += up(features[n * 6 + i]) * up(net.globals[t * 6 + i]);
    g[t] = down(sum);
  }
  __syncthreads();
  if (t < 60 && !loc[t]) {
    int slot = 0;
    for (int i = 0; i < t; i++) slot += !loc[i];
    if (slot < Hand) held[slot] = t;
  }
  if (net.norm) normalize((BF(*)[D])g, (BF(*)[D])g, 1);
  __syncthreads();
  if (t < 3 * D) gt[t] = down(spread(g, net.qkv + t * D, D / 2, t));
  __syncthreads();

  int k = t % W, h = t / W;
  Row key{}, value{};
  if (k < K) {
    const BF *row = k < K - 1 ? net.tokens + (k * 7 + loc[k]) * 3 * D : nullptr;
    key = load(row ? row + D + h * C : gt + D + h * C);
    value = load(row ? row + 2 * D + h * C : gt + 2 * D + h * C);
  }
  for (int c = 0; c < C; c++) v[h * C + c][k] = half(value, c);
  for (int i = 0; i < Hand; i++) {
    Row q = load(net.tokens + held[i] * 7 * 3 * D + h * C);
    s[h * Hand + i][k] =
        k < K ? .25f * dot((const BF *)q.word, (const BF *)key.word, C / 2) : -INFINITY;
  }
  __syncthreads();
  reduce<Heads * Hand>(part, Max{s}, t);
  __syncthreads();
  for (int i = h * Hand; i < (h + 1) * Hand; i++) {
    float m = part[i][0];
    for (int j = 1; j < 8; j++) m = fmaxf(m, part[i][j]);
    s[i][k] = expf(s[i][k] - m);
  }
  __syncthreads();
  reduce<Heads * Hand>(part, Sum{s}, t);
  __syncthreads();
  for (int i = h * Hand; i < (h + 1) * Hand; i++) {
    float sum = 0;
    for (int j = 0; j < 8; j++) sum += part[i][j];
    p[i][k] = down(s[i][k] / sum);
  }
  __syncthreads();

  for (int i = t; i < Hand * D; i += Group)
    y[i / D][i % D] = down(spread(p[i % D / C * Hand + i / D], v[i % D], W / 2, t));
  __syncthreads();
  for (int i = t; i < Hand * D; i += Group)
    x[i / D][i % D] = down(up(net.hand[held[i / D] * D + i % D]) +
                           spread(y[i / D], net.out + i % D * D, D / 2, t));
  __syncthreads();
  normalize(x, net.norm ? y : x, Hand);
  for (int i = t; i < Hand * D; i += Group)
    z[i / D][i % D] =
        down(fmaxf(0, up(down(spread((net.norm ? y : x)[i / D], net.up + i % D * D, D / 2, t)))));
  __syncthreads();
  for (int i = t; i < Hand * D; i += Group)
    y[i / D][i % D] =
        down(up(x[i / D][i % D]) + spread(z[i / D], net.down + i % D * D, D / 2, t));
  __syncthreads();
  if (net.norm != 1) normalize(y, y, Hand);
  if (t < Hand * 12) logits[n * Hand * 12 + t] = spread(y[t / 12], net.head + t % 12 * D, D / 2, t);
}

using Stream = ffi::PlatformStream<hipStream_t>;
template <ffi::DataType T, size_t N> using In = ffi::Buffer<T, N>;
template <ffi::DataType T, size_t N> using Out = ffi::Result<ffi::Buffer<T, N>>;
constexpr auto B16 = ffi::DataType::BF16;
constexpr auto S8 = ffi::DataType::S8;
template <class T> const BF *bits(T &x) { return reinterpret_cast<const BF *>(x.typed_data()); }
template <class T> BF *mut(T &x) { return reinterpret_cast<BF *>(x->typed_data()); }

ffi::Error check(int queries, bool shapes) {
  if ((queries != 8 && queries != K) || !shapes) return ffi::Error::InvalidArgument("attention shapes");
  hipError_t e = hipGetLastError();
  return e == hipSuccess ? ffi::Error::Success() : ffi::Error::Internal(hipGetErrorString(e));
}

// Hand attention keeps its weights for the backward pass. Otherwise they are unused.
ffi::Error run_forward(hipStream_t s, In<B16, 3> &q, Tokens tokens, Out<B16, 3> &out,
                       Out<B16, 4> &weights) {
  int n = q.dimensions()[0], queries = q.dimensions()[1];
  if (queries == Hand) attend_hand<<<n * 4, W, 0, s>>>(bits(q), tokens, mut(out), mut(weights));
  if (queries == K) attend_all<<<n * 4, W, 0, s>>>(bits(q), tokens, mut(out));
  return check(queries, true);
}
ffi::Error run_backward(hipStream_t s, In<B16, 3> &q, Tokens tokens, In<B16, 4> &weights,
                        In<B16, 3> &grad, Out<B16, 3> &dq, Out<B16, 3> &dkv, BF *dglobal) {
  int n = q.dimensions()[0], queries = q.dimensions()[1];
  if (queries == Hand)
    attend_hand_backward<<<n * 4, W, 0, s>>>(n, bits(q), tokens, bits(weights), bits(grad),
                                             mut(dq), mut(dkv), dglobal);
  if (queries == K)
    attend_all_backward<<<n * 4, W, 0, s>>>(n, bits(q), tokens, bits(grad), mut(dq), mut(dkv),
                                            dglobal);
  return check(queries, true);
}

ffi::Error TableForward(hipStream_t s, In<B16, 3> q, In<B16, 2> table, In<B16, 2> global,
                        In<S8, 2> location, Out<B16, 3> out, Out<B16, 4> weights) {
  return run_forward(s, q, {bits(table), bits(global), location.typed_data()}, out, weights);
}
ffi::Error TableBackward(hipStream_t s, In<B16, 3> q, In<B16, 2> table, In<B16, 2> global,
                         In<S8, 2> location, In<B16, 4> weights, In<B16, 3> grad,
                         Out<B16, 3> dq, Out<B16, 3> dkv, Out<B16, 2> dglobal) {
  return run_backward(s, q, {bits(table), bits(global), location.typed_data()}, weights, grad, dq,
                      dkv, mut(dglobal));
}
ffi::Error DenseForward(hipStream_t s, In<B16, 3> q, In<B16, 3> kv, Out<B16, 3> out,
                        Out<B16, 4> weights) {
  return run_forward(s, q, {nullptr, bits(kv), nullptr}, out, weights);
}
ffi::Error DenseBackward(hipStream_t s, In<B16, 3> q, In<B16, 3> kv, In<B16, 4> weights,
                         In<B16, 3> grad, Out<B16, 3> dq, Out<B16, 3> dkv) {
  return run_backward(s, q, {nullptr, bits(kv), nullptr}, weights, grad, dq, dkv, nullptr);
}

ffi::Error RunPolicy(hipStream_t s, In<S8, 2> location, In<B16, 2> features, In<B16, 2> hand,
                     In<B16, 2> tokens, In<B16, 2> globals, In<B16, 2> qkv, In<B16, 2> out,
                     In<B16, 2> up, In<B16, 2> down, In<B16, 2> head,
                     Out<ffi::DataType::F32, 2> logits, int32_t norm) {
  Policy net{bits(hand), bits(tokens), bits(globals), bits(qkv), bits(out),
             bits(up),   bits(down),   bits(head),    norm};
  policy<<<location.dimensions()[0], Group, 0, s>>>(location.typed_data(), bits(features), net,
                                                    logits->typed_data());
  return check(Hand, true);
}

constexpr int groups(int rows) { return (rows + W - 1) / W; }
ffi::Error Project(hipStream_t s, In<B16, 2> h, In<B16, 2> qkv, Out<B16, 2> q, Out<B16, 2> kv) {
  int n = h.dimensions()[0];
  project<<<groups(n), W, 0, s>>>(n, bits(h), bits(qkv), mut(q), mut(kv));
  return check(K, h.dimensions()[1] == D);
}
ffi::Error ProjectBackward(hipStream_t s, In<B16, 2> h, In<B16, 2> qkv_t, In<B16, 2> dq,
                           In<B16, 2> dkv, Out<B16, 2> a, Out<B16, 2> dh) {
  int n = h.dimensions()[0];
  project_backward<<<groups(n), W, 0, s>>>(n, bits(h), bits(qkv_t), bits(dq), bits(dkv), mut(a),
                                           mut(dh));
  return check(K, h.dimensions()[1] == D);
}
ffi::Error Mix(hipStream_t s, In<B16, 2> h, In<B16, 2> context, In<B16, 2> out, In<B16, 2> up,
               In<B16, 2> down, Out<B16, 2> to) {
  int n = h.dimensions()[0];
  Mixing net{bits(out), bits(up), bits(down), nullptr, nullptr, nullptr};
  mix<<<groups(n), W, 0, s>>>(n, bits(h), bits(context), net, mut(to));
  return check(K, h.dimensions()[1] == D && up.dimensions()[0] == D);
}
ffi::Error MixBackward(hipStream_t s, In<B16, 2> h, In<B16, 2> context, In<B16, 2> out,
                       In<B16, 2> up, In<B16, 2> down, In<B16, 2> out_t, In<B16, 2> up_t,
                       In<B16, 2> down_t, In<B16, 2> grad, Out<B16, 2> dh, Out<B16, 2> dcontext,
                       Out<B16, 2> b, Out<B16, 2> hidden, Out<B16, 2> z) {
  int n = h.dimensions()[0];
  Mixing net{bits(out), bits(up), bits(down), bits(out_t), bits(up_t), bits(down_t)};
  mix_backward<<<groups(n), W, 0, s>>>(n, bits(h), bits(context), net, bits(grad), mut(dh),
                                       mut(dcontext), mut(b), mut(hidden), mut(z));
  return check(K, h.dimensions()[1] == D && up.dimensions()[0] == D);
}
ffi::Error Outer(hipStream_t s, In<B16, 2> a, In<B16, 2> b, Out<ffi::DataType::F32, 3> to) {
  int n = a.dimensions()[0], parts = to->dimensions()[0], width = b.dimensions()[1] / D;
  int share = (n + 2 * parts - 1) / (2 * parts) * 2;  // even
  outer<<<parts * width, W, 0, s>>>(n, share, width, bits(a), bits(b), to->typed_data());
  return check(K, a.dimensions()[1] == D);
}

using Logits = ffi::Buffer<ffi::DataType::F32, 2>;
using Partials = ffi::Buffer<ffi::DataType::F32, 3>;
#define B(N) Arg<ffi::Buffer<B16, N>>()
#define R(N) Ret<ffi::Buffer<B16, N>>()
#define L Arg<ffi::Buffer<S8, 2>>()
#define BIND ffi::Ffi::Bind().Ctx<Stream>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(table_forward, TableForward, BIND.B(3).B(2).B(2).L.R(3).R(4));
XLA_FFI_DEFINE_HANDLER_SYMBOL(table_backward, TableBackward, BIND.B(3).B(2).B(2).L.B(4).B(3).R(3).R(3).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(dense_forward, DenseForward, BIND.B(3).B(3).R(3).R(4));
XLA_FFI_DEFINE_HANDLER_SYMBOL(dense_backward, DenseBackward, BIND.B(3).B(3).B(4).B(3).R(3).R(3));
XLA_FFI_DEFINE_HANDLER_SYMBOL(project_forward, Project, BIND.B(2).B(2).R(2).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(project_gradient, ProjectBackward,
                              BIND.B(2).B(2).B(2).B(2).R(2).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(mix_forward, Mix, BIND.B(2).B(2).B(2).B(2).B(2).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(mix_gradient, MixBackward,
                              BIND.B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2)
                                  .R(2).R(2).R(2).R(2).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(outer_product, Outer,
                              BIND.B(2).B(2).Ret<Partials>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(policy_forward, RunPolicy,
                              BIND.L.B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2)
                                  .Ret<Logits>()
                                  .Attr<int32_t>("norm"));
