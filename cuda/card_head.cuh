#pragma once
#include "ppo.cuh"

// FP32 residual on the actor. Layout matches Flax [card_dim,32], [32], [32,2], [2].
namespace cards {
// One thread per placement. Adding the card score after this log-softmax
// makes the placement marginal independent of both draw logits and pile count.
template <int rows>
__global__ void conditional_draw(float *z, const Sample *data, const int *order,
                                 float *prob) {
  int group = blockIdx.x * blockDim.x + threadIdx.x;
  int row = group / 16, id = model_id();
  int src = order ? order[id * N + row] : row;
  const auto *mask = data[id * N + src].mask + (group % 16) * 6;
  int offset = (id * rows * 16 + group) * 6;
  z += offset;
  // Deck draw is legal for every legal placement.
  if (!mask[0]) {
    if (prob)
      for (int d = 0; d < 6; ++d)
        prob[offset + d] = 0;
    return;
  }
  float peak = z[0], sum = 0, e[6];
  for (int d = 1; d < 6; ++d)
    if (mask[d])
      peak = fmaxf(peak, z[d]);
  for (int d = 0; d < 6; ++d) {
    e[d] = mask[d] ? expf(z[d] - peak) : 0;
    sum += e[d];
  }
  float norm = logf(sum);
  for (int d = 0; d < 6; ++d) {
    z[d] = mask[d] ? (z[d] - peak) - norm : 0;
    if (prob)
      prob[offset + d] = e[d] / sum;
  }
}

// The head consumes the unmodified joint gradient first. Backpropagate
// through log-softmax only on the MLP branch, including PPO entropy.
__global__ void draw_backward(float *g, const float *prob) {
  int offset = (model_id() * M * 16 + blockIdx.x * blockDim.x + threadIdx.x) * 6;
  float sum = 0;
  for (int d = 0; d < 6; ++d)
    sum += g[offset + d];
  for (int d = 0; d < 6; ++d)
    g[offset + d] -= prob[offset + d] * sum;
}

constexpr int h_bias = card_dim * 32, out = h_bias + 32, bias = out + 64;
static_assert(bias + 2 == card_weights);
constexpr int tile = 32, chunks = M * 8 / tile;
static_assert(M % tile == 0);
constexpr int per_head = chunks / card_copies;

// A warp evaluates one card. Only the training pass retains activations.
template <bool training, bool suit = false>
__global__ void forward(const float *context, const int *order, const float *w,
                        float *logits, float *inputs, float *hidden) {
  constexpr int rows = training ? M : B;
  const int lane = threadIdx.x % 32, id = model_id();
  const int row = blockIdx.x, slot = threadIdx.x / 32;
  const int src = training ? order[id * N + row] : row;
  const int card = (id * rows + row) * 8 + slot;
  const float *x = context + (id * N + src) * context_dim + (suit ? hand_dim : 0) + slot * card_dim;
  w += id * WStep + (slot % card_copies) * card_weights;
  float v = w[h_bias + lane];
#pragma unroll
  for (int j = 0; j < card_dim; ++j)
    v += x[j] * w[j * 32 + lane];
  v = fmaxf(v, 0.f);
  if constexpr (training) {
    hidden[card * 32 + lane] = v;
    for (int j = lane; j < card_dim; j += 32)
      inputs[card * card_dim + j] = x[j];
  }
  float play = warp_sum(v * w[out + 2 * lane]) + w[bias];
  float discard = warp_sum(v * w[out + 2 * lane + 1]) + w[bias + 1];
  if (lane < 12) {
    float score = lane < 6 ? play : discard;
    if constexpr (suit) logits[card * 12 + lane] = score;
    else logits[card * 12 + lane] += score;
  }
}

// Reduce over cards in fixed order. Avoid floating point atomics across warps.
__global__ void backward(const float *dz, const float *inputs,
                         const float *hidden, const float *w, float *partial,
                         const float *residual = nullptr, const float *extra = nullptr) {
  int lane = threadIdx.x % 32, id = model_id();
  int chunk = blockIdx.x * 4 + threadIdx.x / 32;
  // With independent heads each reduction visits only one hand slot.
  const int head = chunk / per_head;
  w += id * WStep + head * card_weights;
  float dw[card_dim] = {}, db = 0, dp = 0, dd = 0, bp = 0, bd = 0;
  for (int i = 0; i < tile; ++i) {
    int card = id * M * 8 + ((chunk % per_head) * tile + i) * card_copies + head;
    const float *g = dz + card * 12;
    float p = 0, d = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      p += g[j];
      d += g[6 + j];
    }
    float h = hidden[card * 32 + lane];
    bp += p;
    bd += d;
    float projected = use_attention ? residual[card * 32 + lane] : h;
    dp += p * projected;
    dd += d * projected;
    float grad = p * w[out + 2 * lane] + d * w[out + 2 * lane + 1];
    if constexpr (use_attention)
      grad += extra[card * 32 + lane];
    grad = h > 0 ? grad : 0;
    db += grad;
#pragma unroll
    for (int j = 0; j < card_dim; ++j)
      dw[j] += grad * inputs[card * card_dim + j];
  }
  partial += (id * chunks + chunk) * card_weights;
  for (int j = 0; j < card_dim; ++j)
    partial[j * 32 + lane] = dw[j];
  partial[h_bias + lane] = db;
  partial[out + 2 * lane] = dp;
  partial[out + 2 * lane + 1] = dd;
  if (!lane) {
    partial[bias] = bp;
    partial[bias + 1] = bd;
  }
}

__global__ void reduce(const float *partial, float *g) {
  int i = blockIdx.x, id = model_id();
  int head = i / card_weights;
  float v = 0;
  for (int j = threadIdx.x; j < per_head; j += 256)
    v += partial[(id * chunks + head * per_head + j) * card_weights + i % card_weights];
  float sum = block_sum(v);
  if (!threadIdx.x)
    g[id * WStep + i] = sum;
}

// One thread per joint action. The same routing is used for the adjoint.
// Expedition output 0/1 is play/discard. Draw output 0/1 is usable/blocked
// after placement. Stock receives no draw correction. Legality is unchanged.
template <bool reverse, int rows>
__global__ void route(const float *context, const int *order, float *z,
                      float *expedition, float *draw) {
  int row = blockIdx.x, a = threadIdx.x, id = model_id();
  int src = order ? order[id * N + row] : row;
  const float *x = context + (id * N + src) * context_dim;
  int slot = a / 12, discard = a / 6 % 2, pile = a % 6 - 1;
  int color = int(x[color_offset + slot]);
  int offset = (id * rows + row) * 96;
  int e = color * 2 + discard, d = -1;
  if constexpr (suit_heads == 2) {
    if (pile >= 0) {
      const float *s = x + hand_dim + pile * 16;
      float top = !discard && color == pile ? x[slot * 16 + 1] : s[3];
      bool usable = s[2] ? top == 0.f : s[1] > top;
      d = 2 * pile + !usable;
    }
  }
  if constexpr (reverse) {
    __shared__ int ei[96], di[96];
    __shared__ float g[96];
    ei[a] = e;
    di[a] = d;
    g[a] = z[offset + a];
    __syncthreads();
    if (a < 10 * suit_heads) {
      float sum = 0;
      for (int j = 0; j < 96; ++j)
        if ((a < 10 ? ei[j] : di[j]) == a % 10) sum += g[j];
      // backward sums six entries per output. The other five stay zero.
      (a < 10 ? expedition : draw)[offset + (a % 10) * 6] = sum;
    }
  } else {
    z[offset + a] += expedition[offset + e * 6] + (d < 0 ? 0.f : draw[offset + d * 6]);
  }
}

struct SuitCache {
  float *inputs, *hidden, *scores, *grad;
  void init() {
    inputs = alloc<float>(Models * M * hand_dim);
    hidden = alloc<float>(Models * M * 256);
    scores = alloc<float>(Models * M * 96);
    grad = alloc<float>(Models * M * 96);
  }
};
struct Head {
  SuitCache cache[2] = {};
  const int *shuffle = nullptr;
  template <bool training>
  void apply_suits(const float *x, const int *order, const float *w, float *z) {
    if constexpr (suit_heads) {
      constexpr int rows = training ? M : B;
      shuffle = order;
      for (int h = 0; h < suit_heads; ++h) {
        auto &c = cache[h];
        forward<training, true><<<grid_for(rows), 160>>>(x, order, w + (h + 1) * card_weights,
            c.scores, c.inputs, c.hidden);
      }
      route<false, rows><<<grid_for(rows), 96>>>(x, order, z, cache[0].scores, cache[1].scores);
    }
  }
  void suit_gradient(float *dz, const float *w, float *g) {
    if constexpr (suit_heads) {
      route<true, M><<<grid_for(M), 96>>>(context, shuffle, dz, cache[0].grad, cache[1].grad);
      for (int h = 0; h < suit_heads; ++h) {
        auto &c = cache[h];
        int start = (h + 1) * card_weights;
        backward<<<grid_for(chunks / 4), 128>>>(c.grad, c.inputs, c.hidden, w + start, partial);
        reduce<<<grid_for(card_weights), 256>>>(partial, g + start);
      }
    }
  }
  float *context = nullptr, *inputs = nullptr, *hidden = nullptr, *partial = nullptr;
  void init(Optimizer &opt, const std::mt19937 *rng) {
    context = alloc<float>(Models * N * context_dim);
    inputs = alloc<float>(Models * M * hand_dim);
    hidden = alloc<float>(Models * M * 256);
    partial = alloc<float>(Models * chunks * card_weights);
    for (int h = 0; h < suit_heads; ++h) cache[h].init();
    for (int i = 0; i < Models; ++i) {
      // Independent stream keeps the baseline minibatch order intact.
      auto copy = rng[i];
      std::mt19937 gen(copy() ^ 0xca4d1234u);
      std::normal_distribution<float> normal(0, .25f);
      float initial[h_bias];
      for (float &x : initial)
        x = normal(gen);
      for (int h = 0; h < card_copies; ++h)
        CHECK(cudaMemcpy(opt.w + i * WStep + base_weights + h * card_weights,
                         initial, sizeof(initial), cudaMemcpyHostToDevice));
      for (int h = 1; h <= suit_heads; ++h) {
        for (float &x : initial) x = normal(gen);
        CHECK(cudaMemcpy(opt.w + i * WStep + base_weights + h * card_weights,
                         initial, sizeof(initial), cudaMemcpyHostToDevice));
      }
      // alloc() zeroes biases and the output projection.
    }
  }
  void apply(Network &actor, int t) {
    forward<false><<<grid_for(B), 256>>>(context + t * B * context_dim, nullptr,
        actor.opt.w + base_weights, actor.output, nullptr, nullptr);
    apply_suits<false>(context + t * B * context_dim, nullptr, actor.opt.w + base_weights, actor.output);
  }
  void train(Network &actor, const int *order) {
    forward<true><<<grid_for(M), 256>>>(context, order, actor.opt.w + base_weights,
        actor.output, inputs, hidden);
    apply_suits<true>(context, order, actor.opt.w + base_weights, actor.output);
  }
  void gradient(Network &actor) {
    backward<<<grid_for(chunks / 4), 128>>>(actor.output_grad, inputs, hidden,
        actor.opt.w + base_weights, partial);
    reduce<<<grid_for(card_weights * card_copies), 256>>>(partial, actor.opt.g + base_weights);
    suit_gradient(actor.output_grad, actor.opt.w + base_weights, actor.opt.g + base_weights);
  }
};
} // namespace cards
