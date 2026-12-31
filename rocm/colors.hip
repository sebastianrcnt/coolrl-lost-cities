// The color transformer of src/lost_cities_jax/colors.py, one kernel per block and
// direction. XLA with rocBLAS splits a block into about 40 kernels.
//
// A position has 6 tokens, and each thread works on one token. Weights are the same for
// a whole wave, so they arrive as scalars. Reading them takes longer than computing with
// them, so several waves share a token and each computes a part of its outputs. They
// exchange results through the output buffers, which the backward pass needs anyway.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using BF = uint16_t;
constexpr int D = 128, F = 2 * D, C = 32, Heads = D / C;  // token, hidden and head width
constexpr int K = 6, In = 128, Out = 256, Obs = 501;      // tokens, inputs, outputs, view
constexpr int Rows = 30, Lanes = 32, Parts = 8;           // tokens of a group, waves per token
constexpr int Note = 32;                                  // saved floats per token
constexpr int Group = Lanes * Parts, Hand = 8, Rank = 8, Move = 2 + Rank, Draw = 24 * Move;
// Without scores every token averages all tokens equally, and queries and keys get no gradient.
#ifdef UNIFORM
constexpr float Scale = 0;
extern "C" int color_uniform() { return 1; }
#else
constexpr float Scale = 0.17677669529663687f;
extern "C" int color_uniform() { return 0; }
#endif
constexpr float Couple = 0.35355339059327373f;

using Weights = const __attribute__((address_space(4))) uint32_t *;
using Pair = __bf16 __attribute__((ext_vector_type(2)));

__device__ inline float up(BF x) { return __uint_as_float(uint32_t(x) << 16); }
__device__ inline BF down(float x) {  // round to nearest even
  uint32_t u = __float_as_uint(x);
  return (u + 0x7fff + (u >> 16 & 1)) >> 16;
}
__device__ inline uint32_t join(float a, float b) { return down(a) | uint32_t(down(b)) << 16; }
__device__ inline float dot2(uint32_t a, uint32_t b, float s) {
  return __builtin_amdgcn_fdot2_f32_bf16(*(Pair *)&a, *(Pair *)&b, s, false);
}

template <int N> struct Row {
  uint32_t word[N / 2];
  __device__ float at(int c) const { return up(word[c / 2] >> (c % 2 * 16)); }
};
template <int N> __device__ inline Row<N> fetch(const BF *p) {
  Row<N> r;
#pragma unroll
  for (int j = 0; j < N / 8; j++) ((uint4 *)r.word)[j] = ((const uint4 *)p)[j];
  return r;
}
template <int N> __device__ inline void put(BF *p, const Row<N> &r) {
#pragma unroll
  for (int j = 0; j < N / 8; j++) ((uint4 *)p)[j] = ((const uint4 *)r.word)[j];
}
template <int N> __device__ inline float dot(const Row<N> &a, const Row<N> &b) {
  float s = 0;
#pragma unroll
  for (int j = 0; j < N / 2; j++) s = dot2(a.word[j], b.word[j], s);
  return s;
}
template <int N, class G> __device__ inline Row<N> make(G g) {
  Row<N> r;
#pragma unroll
  for (int c = 0; c < N; c += 2) r.word[c / 2] = join(g(c), g(c + 1));
  return r;
}

// s[i] = sum of a[c] W[c, i] for 8 outputs. Matrices are packed as [outputs / 8][D / 2][8]
// words, each holding the weights of two inputs for one output.
//
// The compiler never pairs BF16 dot products, which run twice as fast that way. A pair
// needs accumulators of different parity and row words from different register banks,
// hence the fixed registers. Two weight buffers alternate: one loads while the other
// is used.
using Words = uint32_t __attribute__((ext_vector_type(32)));
using Half = uint32_t __attribute__((ext_vector_type(16)));
using Eight = float __attribute__((ext_vector_type(8)));
__device__ inline void eight(const Row<D> &a, Weights w, float (&s)[8]) {
  Words low, high;
  Half b0, b1, b2, b3;
  Eight sum = 0;
#pragma unroll
  for (int j = 0; j < 32; j++) low[j] = a.word[j], high[j] = a.word[j + 32];
  asm(R"(
    s_load_b512 s[16:31], %[w], 0
    s_load_b512 s[32:47], %[w], 64
    .set J, 0
    .rept 16
      .set S, 16 + (J / 4 %% 2) * 32
      s_wait_kmcnt 0
      .if J < 60
        s_load_b512 s[80-S-16:80-S-1], %[w], J * 32 + 128
        s_load_b512 s[80-S:80-S+15], %[w], J * 32 + 192
      .endif
      .rept 2
        .set I, 0
        .rept 8
          .set A, (I * 2) %% 8 + I / 4
          .set B, A ^ 1
          v_dual_dot2acc_f32_bf16 v[64+A], s[S+A], v[J] :: v_dual_dot2acc_f32_bf16 v[64+B], s[S+8+B], v[J+1]
          .set I, I + 1
        .endr
        .set J, J + 2
        .set S, S + 16
      .endr
    .endr
  )"
      : "+{v[64:71]}"(sum), "=&{s[16:31]}"(b0), "=&{s[32:47]}"(b1), "=&{s[48:63]}"(b2),
        "=&{s[64:79]}"(b3)
      : "{v[0:31]}"(low), "{v[32:63]}"(high), [w] "s"(w));
#pragma unroll
  for (int i = 0; i < 8; i++) s[i] = sum[i];
}
// Move x up four words and append y. Registers cannot be indexed by a loop counter, so
// rows are filled from behind while old values leave at the front.
template <int N> __device__ inline void shift(Row<N> &x, const Row<8> &y) {
#pragma unroll
  for (int j = 0; j < N / 2 - 4; j++) x.word[j] = x.word[j + 4];
#pragma unroll
  for (int j = 0; j < 4; j++) x.word[N / 2 - 4 + j] = y.word[j];
}
// to[c] = g(sums of a W, c). Stores of 64 bytes at once: with 16 bytes per step, cache
// lines were evicted half full and storing took longer than computing.
template <class G>
__device__ inline void emit(BF *to, int outputs, const Row<D> &a, Weights w, G g) {
  constexpr int Burst = D / Parts < 32 ? D / Parts : 32;
  Row<Burst> x{};
#pragma clang loop unroll(disable)
  for (int c = 0; c < outputs; c += 8) {
    float s[8];
    eight(a, w + c * D / 2, s);
    shift(x, g(s, c));
    if (c % Burst == Burst - 8) put(to + c + 8 - Burst, x);
  }
}
__device__ inline Row<8> plain(const float (&s)[8]) {
  return make<8>([&](int i) { return s[i]; });
}
__device__ inline Row<8> positive(const float (&s)[8]) {
  return make<8>([&](int i) { return fmaxf(0, s[i]); });
}
__device__ inline void emit(BF *to, int outputs, const Row<D> &a, Weights w) {
  emit(to, outputs, a, w, [](const float(&s)[8], int) { return plain(s); });
}
// x + a W for some of the outputs.
template <int N> __device__ inline Row<N> add(Row<N> x, const Row<D> &a, Weights w) {
#pragma clang loop unroll(disable)
  for (int c = 0; c < N; c += 8) {
    float s[8];
    eight(a, w + c * D / 2, s);
    shift(x, make<8>([&](int i) { return x.at(i) + s[i]; }));
  }
  return x;
}
__device__ inline float inverse_rms(const Row<D> &v) {
  return 1 / sqrtf(dot(v, v) / D + 1e-5f);
}
__device__ inline Row<D> scaled(const Row<D> &v, float r) {
  return make<D>([&](int c) { return v.at(c) * r; });
}
// to = g plus the gradient dx that passes through x = r h, the normalized row, to h, for
// N channels from `at`. All rows are in memory, and g may be null.
template <int N>
__device__ inline void through_norm(BF *to, const BF *g, const BF *x, float r, const BF *dx, int at) {
  float along = 0;
#pragma clang loop unroll(disable)
  for (int c = 0; c < D; c += 32) {
    Row<32> a = fetch<32>(x + c), b = fetch<32>(dx + c);
#pragma unroll
    for (int j = 0; j < 16; j++) along = dot2(a.word[j], b.word[j], along);
  }
  along /= D;
  Row<N> a = fetch<N>(x + at), b = fetch<N>(dx + at), old{};
  if (g) old = fetch<N>(g + at);
  put(to + at, make<N>([&](int c) { return old.at(c) + r * (b.at(c) - along * a.at(c)); }));
}

// Input row of token c in {0..4: color, 5: global}. See tokens() in colors.py.
__device__ inline Row<In> token(const BF *obs, int c) {
  Row<In> row;
  constexpr uint32_t one = 0x3f80;
#pragma unroll
  for (int j = 0; j < In / 2; j++) {
    uint32_t word = 0;
#pragma unroll
    for (int i = 2 * j; i < 2 * j + 2; i++) {
      // Position in the view for a color row (a) and the global row (b), -1 for none.
      int a = i < 84 ? c * 84 + i : i < 90 ? 423 + (i - 84) * 5 + c
              : i < 96 ? 471 + (i - 90) / 3 * 15 + c * 3 + (i - 90) % 3 : -1;
      int b = i < 97 ? -1 : i < 100 ? 420 + i - 97 : i < 118 ? 453 + i - 100 : -1;
      int at = c < 5 ? a : b;
      uint32_t v = at >= 0 ? obs[at] : i == (c < 5 ? 96 : 118) ? one : 0;
      word |= v << (i % 2 * 16);
    }
    row.word[j] = word;
  }
  return row;
}
// Which token and which part of its outputs a thread computes.
constexpr int Share = D / Parts;
struct Task {
  int part, r, first;
  bool on, lead;
  __device__ explicit Task(int rows) {
    part = __builtin_amdgcn_readfirstlane(threadIdx.x / Lanes);  // same for the whole wave
    int lane = threadIdx.x % Lanes;
    r = blockIdx.x * Rows + lane;
    first = r / K * K;
    on = lane < Rows && r < rows;
    lead = on && part == 0;
  }
  // Start of this part among the given number of outputs, and the weights for it.
  __device__ int from(int outputs) const { return part * (outputs / Parts); }
  __device__ Weights of(Weights w, int outputs) const { return w + from(outputs) * D / 2; }
};
__global__ void embed(int rows, const BF *obs, Weights w, BF *x, BF *h) {
  Task t(rows);
  if (!t.on) return;
  Row<In> row = token(obs + t.r / K * Obs, t.r % K);
  if (t.lead) put(x + t.r * In, row);
  emit(h + t.r * D + t.from(D), Share, row, t.of(w, D));
}

// One attention head: weights p and up to C channels of the result, from channel `at`.
template <int N, class Q>
__device__ inline Row<N> attend(const Row<C> &q, Q row, float (&p)[K], int at = 0) {
  float most = -INFINITY, sum = 0, v[N] = {};
#pragma unroll
  for (int k = 0; k < K; k++) {
    p[k] = Scale * dot(q, fetch<C>(row(k) + D));
    most = fmaxf(most, p[k]);
  }
#pragma unroll
  for (int k = 0; k < K; k++) sum += p[k] = expf(p[k] - most);
#pragma unroll
  for (int k = 0; k < K; k++) {
    p[k] /= sum;
    Row<N> value = fetch<N>(row(k) + 2 * D + at);
#pragma unroll
    for (int c = 0; c < N; c++) v[c] += p[k] * value.at(c);
  }
  return make<N>([&](int c) { return v[c]; });
}

struct Net {
  Weights qkv, out, up, down;
};
struct Saved {  // inputs of each product, attention weights and the two norm factors
  BF *a, *qkv, *context, *b, *z;
  float *note;
};
__global__ void block(int rows, const BF *in, Net w, Saved to, BF *result) {
  Task t(rows);
  float *note = to.note + t.r * Note;
  BF *qkv = to.qkv + t.r * 3 * D, *context = to.context + t.r * D, *z = to.z + t.r * F;
  result += t.r * D;
  if (t.on) {
    Row<D> h = fetch<D>(in + t.r * D);
    float scale = inverse_rms(h);
    h = scaled(h, scale);
    if (t.lead) put(to.a + t.r * D, h), note[Heads * K] = scale;
    emit(qkv + t.from(3 * D), 3 * Share, h, t.of(w.qkv, 3 * D));
  }
  __syncthreads();
  if (t.on) {
#pragma clang loop unroll(disable)
    for (int i = t.part * C; i < D; i += Parts * C) {
      float p[K];
      put(context + i, attend<C>(fetch<C>(qkv + i),
                                 [&](int k) { return to.qkv + (t.first + k) * 3 * D + i; }, p));
#pragma unroll
      for (int k = 0; k < K; k++) note[i / C * K + k] = p[k];
    }
  }
  __syncthreads();
  if (t.on)
    put(result + t.from(D), add(fetch<Share>(in + t.r * D + t.from(D)), fetch<D>(context),
                                t.of(w.out, D)));
  __syncthreads();
  if (t.on) {
    Row<D> h = fetch<D>(result);
    float scale = inverse_rms(h);
    h = scaled(h, scale);
    if (t.lead) put(to.b + t.r * D, h), note[Heads * K + 1] = scale;
    emit(z + t.from(F), 2 * Share, h, t.of(w.up, F),
         [](const float(&s)[8], int) { return positive(s); });
  }
  __syncthreads();
  if (!t.on) return;
  Row<Share> h = fetch<Share>(result + t.from(D));
#pragma clang loop unroll(disable)
  for (int i = 0; i < F; i += D) h = add(h, fetch<D>(z + i), t.of(w.down + i * D / 2, D));
  put(result + t.from(D), h);
}

struct Grads {  // the other factor of each weight gradient, then scratch space
  BF *qkv, *mid, *hidden, *context;
  float *score;
};
// w holds the transposed matrices. result also passes unfinished rows between waves.
__global__ void block_backward(int rows, const BF *grad, Net w, Saved from, Grads to, BF *result) {
  Task t(rows);
  const float *note = from.note + t.r * Note;
  float *score = to.score + t.r * Heads * K;
  BF *context = to.context + t.r * D, *qkv = to.qkv + t.r * 3 * D, *hidden = to.hidden + t.r * F;
  result += t.r * D;
  // Gradient of a row that was multiplied by n inputs' worth of weights.
  auto collect = [&](const BF *rows, int n, Weights w) {
    Row<Share> dx{};
#pragma clang loop unroll(disable)
    for (int i = 0; i < n; i += D) dx = add(dx, fetch<D>(rows + i), t.of(w + i * D / 2, D));
    put(result + t.from(D), dx);
  };
  if (t.on) {
    const BF *z = from.z + t.r * F + t.from(F);
    emit(hidden + t.from(F), 2 * Share, fetch<D>(grad + t.r * D), t.of(w.down, F),
         [&](const float(&s)[8], int c) {
           Row<8> on = fetch<8>(z + c);
           return make<8>([&](int i) { return on.at(i) > 0 ? s[i] : 0; });
         });
  }
  __syncthreads();
  if (t.on) collect(hidden, F, w.up);
  __syncthreads();
  BF *mid = to.mid + t.r * D;
  if (t.on)
    through_norm<Share>(mid, grad + t.r * D, from.b + t.r * D, note[Heads * K + 1], result,
                        t.from(D));
  __syncthreads();
  if (t.on) emit(context + t.from(D), Share, fetch<D>(mid), t.of(w.out, D));
  __syncthreads();
  if (t.on) {
#pragma clang loop unroll(disable)
    for (int i = t.part * C; i < D; i += Parts * C) {
      Row<C> g = fetch<C>(context + i);
      const BF *row = from.qkv + t.first * 3 * D + D + i;
      const float *p = note + i / C * K;
      float s[K], mean = 0, q[C] = {};
#pragma unroll
      for (int k = 0; k < K; k++) {
        s[k] = dot(g, fetch<C>(row + k * 3 * D + D));
        mean += p[k] * s[k];
      }
#pragma unroll
      for (int k = 0; k < K; k++) {
        s[k] = Scale * p[k] * (s[k] - mean);
        score[i / C * K + k] = s[k];
        Row<C> key = fetch<C>(row + k * 3 * D);
#pragma unroll
        for (int c = 0; c < C; c++) q[c] += s[k] * key.at(c);
      }
      put(qkv + i, make<C>([&](int c) { return q[c]; }));
    }
  }
  __syncthreads();
  if (t.on) {
#pragma clang loop unroll(disable)
    for (int i = t.part * C; i < D; i += Parts * C) {
      float key[C] = {}, value[C] = {};
#pragma clang loop unroll(disable)
      for (int k = 0; k < K; k++) {
        float s = to.score[(t.first + k) * Heads * K + i / C * K + t.r % K];
        float p = from.note[(t.first + k) * Note + i / C * K + t.r % K];
        Row<C> q = fetch<C>(from.qkv + (t.first + k) * 3 * D + i);
        Row<C> g = fetch<C>(to.context + (t.first + k) * D + i);
#pragma unroll
        for (int c = 0; c < C; c++) key[c] += s * q.at(c), value[c] += p * g.at(c);
      }
      put(qkv + D + i, make<C>([&](int c) { return key[c]; }));
      put(qkv + 2 * D + i, make<C>([&](int c) { return value[c]; }));
    }
  }
  __syncthreads();
  if (t.on) collect(qkv, 3 * D, w.qkv);
  __syncthreads();
  // dx and the result share a buffer, so the last step writes to spare space first.
  if (t.on)
    through_norm<Share>(context, mid, from.a + t.r * D, note[Heads * K], result, t.from(D));
  __syncthreads();
  if (t.on) put(result + t.from(D), fetch<Share>(context + t.from(D)));
}

// Final normalization and the output columns of each token.
__global__ void finish(int rows, const BF *in, Weights w, BF *x, float *scale, BF *out) {
  Task t(rows);
  if (!t.on) return;
  Row<D> h = fetch<D>(in + t.r * D);
  float r = inverse_rms(h);
  h = scaled(h, r);
  if (t.lead) put(x + t.r * D, h), scale[t.r] = r;
  emit(out + t.r * Out + t.from(Out), Out / Parts, h, t.of(w, Out));
}
__global__ void finish_backward(int rows, const BF *dout, Weights w, const BF *x,
                                const float *scale, BF *sum, BF *dh) {
  Task t(rows);
  dh += t.r * D;
  sum += t.r * D;
  if (t.on) {
    Row<Share> dx{};
#pragma clang loop unroll(disable)
    for (int i = 0; i < Out; i += D)
      dx = add(dx, fetch<D>(dout + t.r * Out + i), t.of(w + i * D / 2, D));
    put(sum + t.from(D), dx);
  }
  __syncthreads();
  if (t.on) through_norm<Share>(dh, nullptr, x + t.r * D, scale[t.r], sum, t.from(D));
}

// Cards of the hand in ascending order, from the first location channel of a view.
__device__ inline void find_hand(const BF *obs, int8_t (&held)[60], int8_t (&hand)[Hand], int t) {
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
template <class R> __device__ inline float score(R row, int card, int discard, int draw) {
  int color = card / 12;
  const BF *move = row(color) + (card % 12 * 2 + discard) * Move;
  const BF *target = row((draw + 5) % 6) + Draw;
  float s = 0;
  for (int i = 0; i < Rank; i++) s += up(move[2 + i]) * up(target[1 + i]);
  s = s * Couple + up(move[0]) + up(target[0]);
  return draw == color + 1 ? s + up(move[1]) : s;
}
__global__ void readout(const BF *obs, const BF *out, float *logits) {
  __shared__ int8_t held[60], hand[Hand];
  int n = blockIdx.x, t = threadIdx.x;  // 96 threads
  find_hand(obs + n * Obs, held, hand, t);
  auto row = [&](int k) { return out + (n * K + k) * Out; };
  logits[n * 96 + t] = score(row, hand[t / 12], t / 6 % 2, t % 6);
}
__global__ void readout_backward(const BF *obs, const BF *out, const float *grad, BF *dout) {
  __shared__ int8_t held[60], hand[Hand], slot[60];
  __shared__ float g[Hand][2][6], move[Hand][2][Rank], draw[6][Rank];
  int n = blockIdx.x, t = threadIdx.x;
  find_hand(obs + n * Obs, held, hand, t);
  out += n * K * Out;
  dout += n * K * Out;
  g[t / 12][t / 6 % 2][t % 6] = grad[n * 96 + t];
  if (t < 60) slot[t] = -1;
  if (t < 6 * Rank) draw[t / Rank][t % Rank] = up(out[(t / Rank + 5) % 6 * Out + Draw + 1 + t % Rank]);
  for (int i = t; i < Hand * 2 * Rank; i += 96) {
    int card = hand[i / (2 * Rank)], discard = i / Rank % 2;
    move[i / (2 * Rank)][discard][i % Rank] =
        up(out[card / 12 * Out + (card % 12 * 2 + discard) * Move + 2 + i % Rank]);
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
    dout[i] = down(s);
  }
}

// The whole forward pass for rollouts. With only a few thousand tokens there are waves to
// spare: 16 share each row, and every one computes 8 of 128 outputs. The arithmetic and
// its order equal the kernels above, and so do the results, bit by bit.
//
// All matrix products run through one loop, because straight code for each would spend
// more time fetching instructions than computing.
struct Step {
  enum From : int8_t { Token, Normal, Context, Wide, WideHigh };
  enum To : int8_t { State, Plain, Positive, Add };
  Weights w;
  int16_t outputs;
  From from;
  To to;
  bool attention;  // follows this product
};
constexpr int Waves = 16, Wave = 32, Seats = 5, Lines = Seats * K, Layers = 8;
struct Policy {
  Step step[2 + 6 * Layers];
  int steps;
};
__global__ void policy(int positions, const BF *obs, Policy net, float *logits) {
  __shared__ alignas(16) BF h[Lines][D], context[Lines][D], wide[Lines][3 * D];
  __shared__ int8_t held[Seats][60], hand[Seats][Hand];
  int part = __builtin_amdgcn_readfirstlane(threadIdx.x / Wave * 8), r = threadIdx.x % Wave, seat = r / K, first = seat * K;
  int n = blockIdx.x * Seats;
  bool on = r < Lines && n + seat < positions;
#pragma clang loop unroll(disable)
  for (int i = 0; i < net.steps; i++) {
    Weights w = net.step[i].w;
    int outputs = net.step[i].outputs;
    auto from = net.step[i].from;
    auto to = net.step[i].to;
    if (on) {
      Row<D> a;
      if (from == Step::Token) {
        a = token(obs + (n + seat) * Obs, r % K);
      } else {
        a = fetch<D>(from == Step::Normal    ? h[r]
                     : from == Step::Context ? context[r]
                     : from == Step::Wide    ? wide[r]
                                             : wide[r] + D);
        if (from == Step::Normal) a = scaled(a, inverse_rms(a));
      }
#pragma clang loop unroll(disable)
      for (int c = part; c < outputs; c += D) {
        float s[8];
        eight(a, w + c * D / 2, s);
        BF *at = (to == Step::State || to == Step::Add ? h[r] : wide[r]) + c;
        Row<8> old = fetch<8>(at);
        put(at, make<8>([&](int j) {
              return to == Step::Positive ? fmaxf(0, s[j]) : to == Step::Add ? old.at(j) + s[j] : s[j];
            }));
      }
    }
    __syncthreads();
    if (!net.step[i].attention) continue;
    if (on) {
      int head = part / C * C;
      float p[K];
      put(context[r] + part, attend<8>(fetch<C>(wide[r] + head),
                                       [&](int k) { return wide[first + k] + head; }, p, part % C));
    }
    __syncthreads();
  }
  int t = threadIdx.x, at = t / 60;
  bool scan = at < Seats && n + at < positions;
  if (scan) held[at][t % 60] = obs[(n + at) * Obs + t % 60 * 7] != 0;
  __syncthreads();
  if (scan && held[at][t % 60]) {
    int slot = 0;
    for (int i = 0; i < t % 60; i++) slot += held[at][i];
    if (slot < Hand) hand[at][slot] = t % 60;
  }
  __syncthreads();
  at = t / 96;
  if (at >= Seats || n + at >= positions) return;
  t %= 96;
  logits[(n + at) * 96 + t] =
      score([&](int k) { return wide[at * K + k]; }, hand[at][t / 12], t / 6 % 2, t % 6);
}

using Stream = ffi::PlatformStream<hipStream_t>;
constexpr auto B16 = ffi::DataType::BF16;
constexpr auto F32 = ffi::DataType::F32;
// Arguments and results are flat rows, so every buffer has two dimensions.
using BIn = ffi::Buffer<B16, 2>;
using FIn = ffi::Buffer<F32, 2>;
using BOut = ffi::Result<BIn>;
using FOut = ffi::Result<FIn>;
template <class T> const BF *bits(T &x) { return reinterpret_cast<const BF *>(x.typed_data()); }
template <class T> BF *mut(T &x) { return reinterpret_cast<BF *>(x.typed_data()); }
template <class T> Weights packed(T &x) { return (Weights)x.typed_data(); }
constexpr int groups(int rows) { return (rows + Rows - 1) / Rows; }
ffi::Error check(bool shapes) {
  if (!shapes) return ffi::Error::InvalidArgument("color transformer shapes");
  hipError_t e = hipGetLastError();
  return e == hipSuccess ? ffi::Error::Success() : ffi::Error::Internal(hipGetErrorString(e));
}

ffi::Error Embed(hipStream_t s, BIn obs, BIn w, BOut x, BOut h) {
  int n = h->dimensions()[0];
  embed<<<groups(n), Group, 0, s>>>(n, bits(obs), packed(w), mut(*x), mut(*h));
  return check(obs.dimensions()[1] == Obs && x->dimensions()[1] == In && h->dimensions()[1] == D);
}
ffi::Error Block(hipStream_t s, BIn h, BIn qkv, BIn out, BIn up, BIn down, BOut a, BOut dqkv,
                 BOut context, BOut b, BOut z, FOut note, BOut to) {
  int n = h.dimensions()[0];
  Net net{packed(qkv), packed(out), packed(up), packed(down)};
  Saved saved{mut(*a), mut(*dqkv), mut(*context), mut(*b), mut(*z), note->typed_data()};
  block<<<groups(n), Group, 0, s>>>(n, bits(h), net, saved, mut(*to));
  return check(h.dimensions()[1] == D && note->dimensions()[1] == Note);
}
ffi::Error BlockBackward(hipStream_t s, BIn grad, BIn qkv, BIn out, BIn up, BIn down, BIn a,
                         BIn q, BIn b, BIn z, FIn note, BOut dqkv, BOut mid, BOut hidden,
                         BOut dcontext, FOut score, BOut to) {
  int n = grad.dimensions()[0];
  Net net{packed(qkv), packed(out), packed(up), packed(down)};
  Saved saved{mut(a), mut(q), nullptr, mut(b), mut(z), note.typed_data()};
  Grads grads{mut(*dqkv), mut(*mid), mut(*hidden), mut(*dcontext), score->typed_data()};
  block_backward<<<groups(n), Group, 0, s>>>(n, bits(grad), net, saved, grads, mut(*to));
  return check(grad.dimensions()[1] == D);
}
ffi::Error Finish(hipStream_t s, BIn h, BIn w, BOut x, FOut scale, BOut out) {
  int n = h.dimensions()[0];
  finish<<<groups(n), Group, 0, s>>>(n, bits(h), packed(w), mut(*x), scale->typed_data(), mut(*out));
  return check(h.dimensions()[1] == D && out->dimensions()[1] == Out);
}
ffi::Error FinishBackward(hipStream_t s, BIn dout, BIn w, BIn x, FIn scale, BOut sum, BOut dh) {
  int n = dout.dimensions()[0];
  finish_backward<<<groups(n), Group, 0, s>>>(n, bits(dout), packed(w), bits(x),
                                              scale.typed_data(), mut(*sum), mut(*dh));
  return check(dout.dimensions()[1] == Out);
}
ffi::Error Readout(hipStream_t s, BIn obs, BIn out, FOut logits) {
  readout<<<obs.dimensions()[0], 96, 0, s>>>(bits(obs), bits(out), logits->typed_data());
  return check(obs.dimensions()[1] == Obs && logits->dimensions()[1] == 96);
}
ffi::Error ReadoutBackward(hipStream_t s, BIn obs, BIn out, FIn grad, BOut dout) {
  readout_backward<<<obs.dimensions()[0], 96, 0, s>>>(bits(obs), bits(out), grad.typed_data(),
                                                         mut(*dout));
  return check(obs.dimensions()[1] == Obs && grad.dimensions()[1] == 96);
}
// All packed matrices in one row: embedding, head, then four per block.
ffi::Error RunPolicy(hipStream_t s, BIn obs, BIn weights, FOut logits, int32_t depth) {
  int n = obs.dimensions()[0], size = In * D + D * Out + depth * (3 + 1 + 2 + 2) * D * D;
  if (depth < 0 || depth > Layers || weights.dimensions()[1] != size) return check(false);
  Weights w = packed(weights);
  auto next = [&](int count) { Weights at = w; w += count / 2; return at; };
  Policy net{};
  auto add = [&](Weights at, int outputs, Step::From from, Step::To to, bool attention = false) {
    net.step[net.steps++] = {at, int16_t(outputs), from, to, attention};
  };
  add(next(In * D), D, Step::Token, Step::State);
  Weights head = next(D * Out);
  for (int i = 0; i < depth; i++) {
    add(next(3 * D * D), 3 * D, Step::Normal, Step::Plain, true);
    add(next(D * D), D, Step::Context, Step::Add);
    add(next(D * F), F, Step::Normal, Step::Positive);
    add(next(D * D), D, Step::Wide, Step::Add);
    add(next(D * D), D, Step::WideHigh, Step::Add);
  }
  add(head, Out, Step::Normal, Step::Plain);
  policy<<<(n + Seats - 1) / Seats, Waves * Wave, 0, s>>>(n, bits(obs), net, logits->typed_data());
  return check(obs.dimensions()[1] == Obs && logits->dimensions()[1] == 96);
}

#define B Arg<BIn>()
#define FL Arg<FIn>()
#define RB Ret<BIn>()
#define RF Ret<FIn>()
#define BIND ffi::Ffi::Bind().Ctx<Stream>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_embed, Embed, BIND.B.B.RB.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_block, Block, BIND.B.B.B.B.B.RB.RB.RB.RB.RB.RF.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_block_gradient, BlockBackward,
                              BIND.B.B.B.B.B.B.B.B.B.FL.RB.RB.RB.RB.RF.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_finish, Finish, BIND.B.B.RB.RF.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_finish_gradient, FinishBackward, BIND.B.B.B.FL.RB.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_readout, Readout, BIND.B.B.RF);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_readout_gradient, ReadoutBackward, BIND.B.B.FL.RB);
XLA_FFI_DEFINE_HANDLER_SYMBOL(color_policy, RunPolicy, BIND.B.B.RF.Attr<int32_t>("depth"));
