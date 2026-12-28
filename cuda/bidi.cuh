#pragma once
#include "bidi_attention.cuh"
#include "bidi_fused.cuh"
#include "bidi_ops.cuh"
#include "ppo.cuh"

namespace bidi {
constexpr int square = width * width, heads = width / 16;
constexpr bool fast_ff = width == 64;
#ifdef PPO_BIDI_FUSED
constexpr bool fused = true;
constexpr bool pre_ff = pre && fast_ff;
#else
constexpr bool fused = false;
constexpr bool pre_ff = false;
#endif
static_assert(B >= 420 && M >= B && M % 64 == 0);
template <int width> struct Layer {
  int capacity;
  BF *normalized = pre ? alloc<BF>(capacity * 64 * width) : nullptr;
  BF *qkv;
  BF *mix, *mid, *hidden, *y;
  float *ia, *ib;
  Layer(int rows, bool dictionary, int batch)
      : capacity(batch), qkv(alloc<BF>(
            fused ? (dictionary
                         ? (capacity + 432) * (3 * width)
                         : capacity * 64 * (rows == capacity * 8 ? (2 * width) : (3 * width)))
                  : capacity * 64 * (3 * width))),
        mix(alloc<BF>(rows * width)), mid(alloc<BF>(rows * width)),
        hidden(alloc<BF>(rows * ff)), y(alloc<BF>(rows * width)),
        ia(alloc<float>(pre ? capacity * 64 : rows)), ib(alloc<float>(rows)) {}
};
template <int Capacity, int width = bidi::width, int Blocks = max_layers,
          bool Policy = true> struct Encoder {
  static constexpr int square = width * width, heads = width / 16;
  static constexpr bool pre_ff = pre && fused && width == 64;
  using Cache = Layer<width>;
  float *table_inv = pre && fused ? alloc<float>(Capacity + 432) : nullptr;
  float *final_inv = final_norm ? alloc<float>(Capacity * 8) : nullptr;
  cublasHandle_t handle;
  Optimizer &opt;
  BF *input[1] = {alloc<BF>(Capacity * AStride)};
  BF *x = alloc<BF>(Capacity * 64 * width);
  int *inv = alloc<int>(Capacity * 60);
  // 420 discrete embeddings, one zero padding row and 11 alignment rows.
  int *index = fused ? alloc<int>(Capacity * 64) : nullptr;
  BF *table = fused ? alloc<BF>((Capacity + 432) * width) : nullptr;
  BF *hands = fused ? alloc<BF>(Capacity * 8 * width) : nullptr;
  BF *q = fused ? alloc<BF>(Capacity * 8 * width) : nullptr;
  BF *dq = fused ? alloc<BF>(Capacity * 8 * width) : nullptr;
  std::vector<Cache> cache;
  int active=layers;
  float accumulate = 0;
  float *output = alloc<float>(Capacity * 96), *output_grad = alloc<float>(Capacity * 96);
  BF *delta = alloc<BF>(Capacity * 64 * width), *scratch = alloc<BF>(Capacity * 64 * width),
     *f = alloc<BF>(Capacity * 64 * (width > ff ? width : ff)),
     *dqkv = alloc<BF>(Capacity * 64 * (3 * width)),
     *res = (fused || pre_ff) ? alloc<BF>(Capacity * 64 * width) : nullptr;
  float *tmp = alloc<float>(groups * 426 * width);
  static constexpr int first = 426 * width, head = first + depth * slab;
  static constexpr int offset_of(int i) { return first + (i % depth) * slab; }
  static_assert(!Policy || head + width * 12 == bidi_weights);
  Encoder(cublasHandle_t h, Optimizer &o) : handle(h), opt(o) {
    for (int i = 0; i < Blocks; i++)
      cache.emplace_back(i == Blocks - 1 ? Capacity * 8 : Capacity * 64,
                         Policy && i == 0 && Blocks > 1, Capacity);
  }
  Encoder(cublasHandle_t h, Optimizer &o, std::mt19937 &rng) : Encoder(h, o) {
    auto local = rng;
    // Advance the shared RNG exactly like the baseline MLP, retaining its
    // initial critic, shuffle sequence and deal seed.
    for (int i : {501, 512, 512, 96}) {
      std::normal_distribution<float> dist(0, 1 / sqrtf(float(i)));
      for (int j = 0; j < i * 512; j++)
        (void)dist(rng);
    }
    std::vector<float> w(bidi_weights);
    auto init = [&](int start, int end, float scale) {
      std::normal_distribution<float> dist(0, scale);
      for (int i = start; i < end; i++)
        w[i] = dist(local);
    };
    init(0, first, 1.f);
    for (int i = 0; i < depth; i++) {
      int off = offset_of(i);
      init(off, off + 4 * square + width * ff, 1.f / sqrtf(width));
      init(off + 4 * square + width * ff, off + slab, 1.f / sqrtf(ff));
    }
    init(head, bidi_weights, .1f / sqrtf(width));
    CHECK(cudaMemcpy(opt.w, w.data(), w.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
  }
  template <class Out>
  void mm(int m, int n, int k, const BF *a, const BF *b, Out *c,
          bool ta = false, bool tb = false, float beta = 0, int lda = 0,
          int ldc = 0) {
    float one = 1;
    CHECK(cublasGemmEx(handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                       tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &one, a,
                       CUDA_R_16BF, lda ? lda : (ta ? k : m), b, CUDA_R_16BF,
                       tb ? n : k, tb ? &accumulate : &beta, c,
                       sizeof(Out) == 4 ? CUDA_R_32F : CUDA_R_16BF,
                       ldc ? ldc : m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  void grad(int offset, int rows, int out, BF *a, BF *dy, BF *dx,
            float beta = 0) {
    mm(out, width, rows, dy, a, opt.g + offset, false, true);
    mm(width, rows, out, opt.bf + offset, dy, dx, true, false, beta);
  }
  template <bool last, bool initial>
  void project_attention(Cache &l, BF *a, int n, int offset) {
    auto w = opt.bf + offset;
    int rows = n * (last ? 8 : 64);
    if constexpr (fused && last) {
      select_hand<width><<<n * width / 256, 256>>>(a, hands);
      mm(width, rows, width, w, hands, q, false, false, 0, (3 * width));
      mm((2 * width), n * 64, width, w + width, a, l.qkv, false, false, 0,
         (3 * width));
    } else if constexpr (fused && initial)
      mm((3 * width), n + 432, width, w, table, l.qkv);
    else
      mm((3 * width), n * 64, width, w, a, l.qkv);
    attend<width, false, last, fused && initial, fused && last>
        <<<n, heads * 32>>>(l.qkv, l.mix, nullptr, nullptr, index, q, dq);
  }
  template <bool last, bool initial>
  void encode_layer(Cache &l, BF *a, int n, int offset) {
    auto w = opt.bf + offset;
    int rows = n * (last ? 8 : 64);
    project_attention<last, initial>(l, a, n, offset);
    if constexpr (fused && fast_ff) {
      if (n == Capacity)
        fused_path<true, last><<<rows / 64, (2 * width)>>>(
            w + 3 * 4096, a, l.mix, l.mid, l.hidden, l.y, l.ia, l.ib);
      else
        fused_path<false, last><<<rows / 64, (2 * width)>>>(
            w + 3 * 4096, a, l.mix, l.mid, l.hidden, l.y, l.ia, l.ib);
      return;
    }
    mm(width, rows, width, w + 3 * square, l.mix, l.mid);
    residual<width, last, false><<<rows / 8, 256>>>(l.mid, a, l.ia);
    mm(ff, rows, width, w + 4 * square, l.mid, l.hidden);
    relu<false><<<rows * ff / 512, 256>>>(l.hidden, nullptr);
    mm(width, rows, ff, w + 4 * square + width * ff, l.hidden, l.y);
    residual<width, false, false><<<rows / 8, 256>>>(l.y, l.mid, l.ib);
  }
  template <bool last, bool initial>
  void back_layer(Cache &l, BF *a, int n, int offset, BF *d, BF *e) {
    int rows = n * (last ? 8 : 64);
    BF *dmix = res;
    if constexpr (fused && fast_ff) {
      fused_vjp<<<rows / 64, 128>>>(opt.bf + offset + 3 * square, d, e, f, res,
                                    l.mid, l.hidden, l.y, l.ia, l.ib);
      mm(width, ff, rows, e, l.hidden, opt.g + offset + 4 * square + width * ff,
         false, true);
      mm(ff, width, rows, f, l.mid, opt.g + offset + 4 * square, false, true);
      mm(width, width, rows, d, l.mix, opt.g + offset + 3 * square, false,
         true);
    } else {
      residual<width, false, true><<<rows / 8, 256>>>(d, e, l.ib, l.y);
      int up = offset + 4 * square, down = up + width * ff;
      mm(width, ff, rows, d, l.hidden, opt.g + down, false, true);
      mm(ff, rows, width, opt.bf + down, d, f, true);
      relu<true><<<rows * ff / 512, 256>>>(f, l.hidden);
      mm(ff, width, rows, f, l.mid, opt.g + up, false, true);
      mm(width, rows, ff, opt.bf + up, f, e, true, false, 1);
      if constexpr (last && !fused)
        CHECK(cudaMemsetAsync(d, 0, n * 64 * width * sizeof(BF),
                              cudaStreamPerThread));
      residual<width, last && !fused, true><<<rows / 8, 256>>>(e, d, l.ia, l.mid);
      grad(offset + 3 * square, rows, width, l.mix, e, f);
      dmix = f;
    }
    attend<width, true, last, fused && initial, fused && last>
        <<<n, heads * 32>>>(l.qkv, nullptr, dmix, dqkv, index, q, dq);
    if constexpr (fused && last) {
      mm(width, width, rows, dq, hands, opt.g + offset, false, true, 0, 0,
         3 * width);
      mm(2 * width, width, n * 64, dqkv, a, opt.g + offset + width, false, true,
         0, 0, 3 * width);
      mm(width, rows, width, opt.bf + offset, dq, d, true, false, 1, 3 * width);
      expand<width><<<n * width / 32, 256>>>(d, e);
      mm(width, n * 64, 2 * width, opt.bf + offset + width, dqkv, e, true,
         false, 1, 3 * width);
    } else
      grad(offset, n * 64, 3 * width, a, dqkv, d, 1);
  }
  template <bool last, bool initial = false>
  void encode_pre(Cache &l, BF *a, int n, int offset) {
    int rows = n * (last ? 8 : 64);
    auto w = opt.bf + offset;
    if constexpr (initial && fused)
      residual<width, false, false, true><<<(n + 432) / 8, 256>>>(
          table, nullptr, table_inv, nullptr, table);
    // Indexed rollout needs only the normalized dictionary. Weight gradients
    // in training still consume the normalized, expanded sequence.
    if (!initial || !fused || n == Capacity)
      residual<width, false, false, true><<<n * 8, 256>>>(
          a, nullptr, l.ia, nullptr, l.normalized);
    project_attention<last, initial>(l, l.normalized, n, offset);
    if constexpr (pre_ff) {
      if (n == Capacity)
        fused_path<true, last><<<rows / 64, 128>>>(
            w + 3 * square, a, l.mix, l.mid, l.hidden, l.y, l.ib, final_inv);
      else
        fused_path<false, last><<<rows / 64, 128>>>(
            w + 3 * square, a, l.mix, l.mid, l.hidden, l.y, l.ib, final_inv);
      return;
    }
    mm(width, rows, width, w + 3 * square, l.mix, l.y);
    add_skip<width, last><<<rows * width / 512, 256>>>(l.y, a);
    residual<width, false, false, true><<<rows / 8, 256>>>(
        l.y, nullptr, l.ib, nullptr, l.mid);
    mm(ff, rows, width, w + 4 * square, l.mid, l.hidden);
    relu<false><<<rows * ff / 512, 256>>>(l.hidden, nullptr);
    mm(width, rows, ff, w + 4 * square + width * ff, l.hidden, l.y,
       false, false, 1);
    if constexpr (last && final_norm)
      residual<width, false, false, true><<<rows / 8, 256>>>(
          l.y, nullptr, final_inv, nullptr, l.y);
  }
  template <bool last, bool initial = false>
  void back_pre(Cache &l, int n, int offset, BF *d, BF *e) {
    int rows = n * (last ? 8 : 64);
    if constexpr (last && final_norm)
      residual<width, false, true><<<rows / 8, 256>>>(d, nullptr, final_inv, l.y);
    int up = offset + 4 * square, down = up + width * ff;
    if constexpr (pre_ff) {
      fused_vjp<<<rows / 64, 128>>>(opt.bf + offset + 3 * square, d, e, f,
                                    res, l.mid, l.hidden, l.y, l.ib, nullptr);
      mm(width, ff, rows, e, l.hidden, opt.g + down, false, true);
      mm(ff, width, rows, f, l.mid, opt.g + up, false, true);
      mm(width, width, rows, d, l.mix, opt.g + offset + 3 * square, false, true);
      std::swap(d, e);
    } else {
      mm(width, ff, rows, d, l.hidden, opt.g + down, false, true);
      mm(ff, rows, width, opt.bf + down, d, f, true);
      relu<true><<<rows * ff / 512, 256>>>(f, l.hidden);
      grad(up, rows, ff, l.mid, f, e);
      residual<width, false, true><<<rows / 8, 256>>>(e, nullptr, l.ib, l.mid);
      add_skip<width, false><<<rows * width / 512, 256>>>(e, d);
      grad(offset + 3 * square, rows, width, l.mix, e, f);
    }
    attend<width, true, last, fused && initial, fused && last><<<n, heads * 32>>>(
        l.qkv, nullptr, pre_ff ? res : f, dqkv, index, q, dq);
    if constexpr (fused && last) {
      mm(width, width, rows, dq, hands, opt.g + offset, false, true, 0, 0,
         3 * width);
      mm(2 * width, width, n * 64, dqkv, l.normalized, opt.g + offset + width,
         false, true, 0, 0, 3 * width);
      mm(width, rows, width, opt.bf + offset, dq, f, true, false, 0, 3 * width);
      expand<width><<<n * width / 32, 256>>>(f, d);
      mm(width, n * 64, 2 * width, opt.bf + offset + width, dqkv, d, true,
         false, 1, 3 * width);
    } else
      grad(offset, n * 64, 3 * width, l.normalized, dqkv, d);
    residual<width, false, true><<<n * 8, 256>>>(d, nullptr, l.ia, l.normalized);
    // Only hand tokens have a direct residual path in the last block.
    if constexpr (last) {
      expand<width><<<n * width / 32, 256>>>(e, f);
      add_skip<width, false><<<n * 64 * width / 512, 256>>>(d, f);
    } else
      add_skip<width, false><<<n * 64 * width / 512, 256>>>(d, e);
  }
  void forward(int n) {
    encode<<<n, 256>>>(input[0], opt.bf, x, inv, index, table);
    for (int i = 0; i < active; i++) {
      auto &l = i==active-1?cache.back():cache[i];
      auto in = i ? cache[i - 1].y : x;
      int off = offset_of(i);
      if constexpr (pre) {
        if (i == active - 1)
          encode_pre<true>(l, in, n, off);
        else if (i == 0)
          encode_pre<false, true>(l, in, n, off);
        else
          encode_pre<false>(l, in, n, off);
      } else if (i == active - 1)
        encode_layer<true, false>(l, in, n, off);
      else if (i == 0)
        encode_layer<false, true>(l, in, n, off);
      else
        encode_layer<false, false>(l, in, n, off);
    }
    mm(12, n * 8, width, opt.bf + head, cache.back().y, output);
  }
  void backward(int n) {
    cast_bf<<<blocks(n * 96), 256>>>(output_grad, scratch, n * 96);
    grad(head, n * 8, 12, cache.back().y, scratch, delta);
    BF *dx = delta, *other = scratch;
    for (int i = active - 1; i >= 0; i--) {
      auto &l = i==active-1?cache.back():cache[i];
      auto in = i ? cache[i - 1].y : x;
      int off = offset_of(i);
      // Reverse-mode through tied blocks sums all uses into the same slab.
      accumulate = i + depth < active ? 1.f : 0.f;
      if constexpr (pre) {
        if (i == active - 1)
          back_pre<true>(l, n, off, dx, other);
        else if (i == 0)
          back_pre<false, true>(l, n, off, dx, other);
        else
          back_pre<false>(l, n, off, dx, other);
        if constexpr (pre_ff)
          std::swap(dx, other);
      } else if (i == active - 1) {
        back_layer<true, false>(l, in, n, off, dx, other);
        if constexpr (fused)
          std::swap(dx, other);
      } else if (i == 0)
        back_layer<false, true>(l, in, n, off, dx, other);
      else
        back_layer<false, false>(l, in, n, off, dx, other);
    }
    accumulate = 0;
    bucket<<<groups * 61 / 4, (2 * width)>>>(dx, inv, input[0], tmp);
    reduce_buckets<<<blocks(426 * width), 256>>>(tmp, opt.g);
  }
};
using Actor = Encoder<M>;
} // namespace bidi
