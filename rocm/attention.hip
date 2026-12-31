// Card attention for src/lost_cities_jax/bidi.py as one kernel per direction.
// XLA otherwise splits it into a dozen kernels that mostly rearrange memory.
//
// One work group handles one head of one position: Q queries over 61 tokens of
// 16 channels. Inputs, outputs and attention weights are BF16; sums are FP32.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using BF = uint16_t;
constexpr int K = 61, C = 16, W = 64, D = 64;  // tokens, channels, threads, position width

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

constexpr int even(int x) { return x + (x & 1); }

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

// Weights are saved as [n, 4, Q, W] BF16 with zeros past the last key.
template <int Q>
__global__ void forward(const BF *q, Tokens tokens, BF *out, BF *weights) {
  __shared__ alignas(16) BF v[C][W], p[Q][W];
  __shared__ float s[Q][W], part[Q][8];
  int n = blockIdx.x / 4, h = blockIdx.x % 4, t = threadIdx.x;
  Row key{}, value{};
  const BF *row = t < K ? tokens.row(n, t) + h * C : nullptr;
  if (row) key = load(row), value = load(row + D);
  for (int c = 0; c < C; c++) v[c][t] = half(value, c);
  __syncthreads();
  for (int i = 0; i < Q; i++) {
    Row query = load(q + (n * Q + i) * D + h * C);
    s[i][t] = row ? .25f * dot((const BF *)query.word, (const BF *)key.word, C / 2) : -INFINITY;
  }
  __syncthreads();
  reduce<Q>(part, Max{s}, t);
  __syncthreads();
  for (int i = 0; i < Q; i++) {
    float m = part[i][0];
    for (int j = 1; j < 8; j++) m = fmaxf(m, part[i][j]);
    s[i][t] = expf(s[i][t] - m);
  }
  __syncthreads();
  reduce<Q>(part, Sum{s}, t);
  __syncthreads();
  for (int i = 0; i < Q; i++) {
    float sum = 0;
    for (int j = 0; j < 8; j++) sum += part[i][j];
    BF x = down(s[i][t] / sum);
    p[i][t] = x;
    weights[(blockIdx.x * Q + i) * W + t] = x;
  }
  __syncthreads();
  for (int i = t; i < Q * C; i += W)
    out[(n * Q + i / C) * D + h * C + i % C] = down(spread(p[i / C], v[i % C], W / 2, t));
}

// For table tokens dkv is [60, n, 2, D], so each card's rows are contiguous when
// they are summed into the table, and dglobal is [n, 2, D]. Later blocks write
// [n, K, 2, D] to dkv.
template <int Q>
__global__ void backward(int count, const BF *q, Tokens tokens, const BF *weights, const BF *grad,
                         BF *dq, BF *dkv, BF *dglobal) {
  constexpr int E = even(Q);
  __shared__ alignas(16) BF qt[C][E], gt[C][E], k[C][W], ds[Q][W];
  __shared__ float s[Q][W], part[Q][8];
  int n = blockIdx.x / 4, h = blockIdx.x % 4, t = threadIdx.x;
  for (int i = t; i < E * C; i += W) {
    int r = i / C, c = i % C, at = (n * Q + r) * D + h * C + c;
    BF x = r < Q ? grad[at] : 0;
    gt[c][r] = x;
    qt[c][r] = r < Q ? q[at] : 0;
  }
  Row key{}, value{};
  alignas(4) BF p[E], d[E];
  const BF *row = t < K ? tokens.row(n, t) + h * C : nullptr;
  if (row) key = load(row), value = load(row + D);
  for (int c = 0; c < C; c++) k[c][t] = half(key, c);
  for (int i = 0; i < E; i++) p[i] = i < Q ? weights[(blockIdx.x * Q + i) * W + t] : 0;
  __syncthreads();
  float a[Q];
  for (int i = 0; i < Q; i++) {
    Row g = load(grad + (n * Q + i) * D + h * C);
    a[i] = dot((const BF *)g.word, (const BF *)value.word, C / 2);
    s[i][t] = a[i] * up(p[i]);
  }
  __syncthreads();
  reduce<Q>(part, Sum{s}, t);
  __syncthreads();
  for (int i = 0; i < E; i++) {
    d[i] = 0;
    if (i >= Q) continue;
    float mean = 0;
    for (int j = 0; j < 8; j++) mean += part[i][j];
    ds[i][t] = d[i] = down(.25f * up(p[i]) * (a[i] - mean));
  }
  __syncthreads();
  for (int i = t; i < Q * C; i += W)
    dq[(n * Q + i / C) * D + h * C + i % C] = down(spread(ds[i / C], k[i % C], W / 2, t));
  if (!row) return;
  BF *to = !tokens.table ? dkv + (n * K + t) * 2 * D
           : t < K - 1   ? dkv + (t * count + n) * 2 * D
                         : dglobal + n * 2 * D;
  to += h * C;
  Row dk, dv;
  for (int c = 0; c < C; c += 2) {
    dk.word[c / 2] = down(dot(d, qt[c], E / 2)) | uint32_t(down(dot(d, qt[c + 1], E / 2))) << 16;
    dv.word[c / 2] = down(dot(p, gt[c], E / 2)) | uint32_t(down(dot(p, gt[c + 1], E / 2))) << 16;
  }
  store(to, dk);
  store(to + D, dv);
}

// The whole one-block actor for rollouts, where launching sixteen kernels per ply
// costs more than the arithmetic. One group plays one position. Weight matrices
// arrive transposed, [outputs, inputs], so every product is a contiguous dot.
constexpr int Hand = 8, Heads = D / C, Group = 256;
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

template <class... A>
ffi::Error run_forward(hipStream_t s, int n, int queries, A... a) {
  if (queries == 8) forward<8><<<n * 4, W, 0, s>>>(a...);
  if (queries == K) forward<K><<<n * 4, W, 0, s>>>(a...);
  return check(queries, true);
}
template <class... A>
ffi::Error run_backward(hipStream_t s, int n, int queries, A... a) {
  if (queries == 8) backward<8><<<n * 4, W, 0, s>>>(n, a...);
  if (queries == K) backward<K><<<n * 4, W, 0, s>>>(n, a...);
  return check(queries, true);
}

ffi::Error TableForward(hipStream_t s, In<B16, 3> q, In<B16, 2> table, In<B16, 2> global,
                        In<S8, 2> location, Out<B16, 3> out, Out<B16, 4> weights) {
  return run_forward(s, q.dimensions()[0], q.dimensions()[1], bits(q),
                     Tokens{bits(table), bits(global), location.typed_data()}, mut(out), mut(weights));
}
ffi::Error TableBackward(hipStream_t s, In<B16, 3> q, In<B16, 2> table, In<B16, 2> global,
                         In<S8, 2> location, In<B16, 4> weights, In<B16, 3> grad, Out<B16, 3> dq, Out<B16, 3> dkv,
                         Out<B16, 2> dglobal) {
  return run_backward(s, q.dimensions()[0], q.dimensions()[1], bits(q),
                      Tokens{bits(table), bits(global), location.typed_data()}, bits(weights), bits(grad), mut(dq),
                      mut(dkv), mut(dglobal));
}
ffi::Error DenseForward(hipStream_t s, In<B16, 3> q, In<B16, 3> kv, Out<B16, 3> out,
                        Out<B16, 4> weights) {
  return run_forward(s, q.dimensions()[0], q.dimensions()[1], bits(q),
                     Tokens{nullptr, bits(kv), nullptr}, mut(out), mut(weights));
}
ffi::Error DenseBackward(hipStream_t s, In<B16, 3> q, In<B16, 3> kv, In<B16, 4> weights,
                         In<B16, 3> grad,
                         Out<B16, 3> dq, Out<B16, 3> dkv) {
  return run_backward(s, q.dimensions()[0], q.dimensions()[1], bits(q),
                      Tokens{nullptr, bits(kv), nullptr}, bits(weights), bits(grad), mut(dq), mut(dkv), nullptr);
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

using Logits = ffi::Buffer<ffi::DataType::F32, 2>;
#define B(N) Arg<ffi::Buffer<B16, N>>()
#define R(N) Ret<ffi::Buffer<B16, N>>()
#define L Arg<ffi::Buffer<S8, 2>>()
#define BIND ffi::Ffi::Bind().Ctx<Stream>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(table_forward, TableForward, BIND.B(3).B(2).B(2).L.R(3).R(4));
XLA_FFI_DEFINE_HANDLER_SYMBOL(table_backward, TableBackward, BIND.B(3).B(2).B(2).L.B(4).B(3).R(3).R(3).R(2));
XLA_FFI_DEFINE_HANDLER_SYMBOL(dense_forward, DenseForward, BIND.B(3).B(3).R(3).R(4));
XLA_FFI_DEFINE_HANDLER_SYMBOL(dense_backward, DenseBackward, BIND.B(3).B(3).B(4).B(3).R(3).R(3));
XLA_FFI_DEFINE_HANDLER_SYMBOL(policy_forward, RunPolicy,
                              BIND.L.B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2).B(2)
                                  .Ret<Logits>()
                                  .Attr<int32_t>("norm"));
