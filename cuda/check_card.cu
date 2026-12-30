// Differential test on real mid-game states from a context-head checkpoint.
#include "attention.cuh"
#include "checkpoint.cuh"
#include <fstream>

static_assert(Models == 1 && use_cards);

__global__ void features(Game *games, float *views, float *context, Sample *data) {
  __shared__ float v[2][681];
  int i = blockIdx.x;
  Game &game = games[i];
  if (threadIdx.x < 32)
    game.legal(data[i].mask, context + i * context_dim);
  game.observe(v);
  for (int j = threadIdx.x; j < 501; j += blockDim.x)
    views[i * 501 + j] = v[game.turn][j];
}

void write_buffer(std::ofstream &f, const float *ptr, int size) {
  std::vector<float> host(size);
  CHECK(cudaMemcpy(host.data(), ptr, sizeof(float) * size, cudaMemcpyDeviceToHost));
  f.write(reinterpret_cast<const char *>(host.data()), sizeof(float) * size);
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  Optimizer opt(model_weights);
  auto games = alloc<Game>(B);
  std::mt19937 rng;
  unsigned seed;
  ActiveHead head;
  head.init(opt, &rng);
  checkpoint::restore(argv[1], opt, games, rng, seed, false);
  auto obs = alloc<float>(B * 501);
  auto context = head.context;
  auto data = alloc<Sample>(B);
  features<<<B, 128>>>(games, obs, context, data);
  float *w = opt.w + base_weights;
  auto logits = alloc<float>(B * 96);
  if constexpr (use_attention)
    attention::forward<false><<<B, 256>>>(context, nullptr, w, logits, nullptr, nullptr, {});
  else
    cards::forward<false><<<B, 256>>>(context, nullptr, w, logits, nullptr, nullptr);
#if PPO_CARD_HEAD >= 6
  // Reuse the rollout cache across turns. Its contents must be overwritten.
  auto previous = alloc<float>(B * 96);
  head.apply_suits<false>(context, nullptr, w, previous);
  head.apply_suits<false>(context, nullptr, w, logits);
#endif

  std::vector<int> order(M);
  std::vector<float> dy(M * 96);
  for (int i = 0; i < M; ++i)
    order[i] = (i * 31 + 7) % B;
  for (float &y : dy)
    y = (int(rng() % 201) - 100) / (100.f * M);
  auto idx = alloc<int>(M);
  auto dz = alloc<float>(M * 96);
  CHECK(cudaMemcpy(idx, order.data(), M * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dz, dy.data(), dy.size() * sizeof(float), cudaMemcpyHostToDevice));
  auto train = alloc<float>(M * 96);
#if PPO_CARD_HEAD == 2
  attention::forward<true><<<M, 256>>>(context, idx, w, train, head.inputs,
                                       head.hidden, head.cache);
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetStream(handle, cudaStreamPerThread));
  head.gradients(handle, opt, dz);
  CHECK(cublasDestroy(handle));
#else
  cards::forward<true><<<M, 256>>>(context, idx, w, train, head.inputs, head.hidden);
  head.apply_suits<true>(context, idx, w, train);
  cards::backward<<<cards::chunks / 4, 128>>>(dz, head.inputs, head.hidden, w, head.partial);
  cards::reduce<<<card_weights * card_copies, 256>>>(head.partial, opt.g + base_weights);
  head.suit_gradient(dz, w, opt.g + base_weights);
#endif

  std::ofstream f(argv[2], std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  write_buffer(f, obs, B * 501);
  write_buffer(f, context, B * context_dim);
  write_buffer(f, logits, B * 96);
  write_buffer(f, train, M * 96);
  write_buffer(f, dz, M * 96);
  write_buffer(f, opt.g + base_weights, head_weights);
#if PPO_CARD_HEAD == 5
  // Identical synthetic draw logits in rollout and shuffled training order.
  std::vector<Sample> samples(B);
  CHECK(cudaMemcpy(samples.data(), data, B * sizeof(Sample), cudaMemcpyDeviceToHost));
  std::vector<float> mask(B * 96), raw(B * 96), shuffled(M * 96);
  for (int j = 0; j < B * 96; ++j) {
    mask[j] = samples[j / 96].mask[j % 96];
    raw[j] = (int(rng() % 2001) - 1000) * .01f;
  }
  for (int j = 0; j < M * 96; ++j) {
    int k = order[j / 96] * 96 + j % 96;
    shuffled[j] = raw[k];
    dy[j] *= mask[k];
  }
  auto prob = alloc<float>(M * 96);
  CHECK(cudaMemcpy(logits, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(train, shuffled.data(), shuffled.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dz, dy.data(), dy.size() * sizeof(float), cudaMemcpyHostToDevice));
  cards::conditional_draw<B><<<B * 16 / 128, 128>>>(logits, data, nullptr, nullptr);
  cards::conditional_draw<M><<<M * 16 / 128, 128>>>(train, data, idx, prob);
  cards::draw_backward<<<M * 16 / 128, 128>>>(dz, prob);
  f.write(reinterpret_cast<const char *>(mask.data()), mask.size() * sizeof(float));
  f.write(reinterpret_cast<const char *>(raw.data()), raw.size() * sizeof(float));
  write_buffer(f, logits, B * 96);
  write_buffer(f, train, M * 96);
  write_buffer(f, dz, M * 96);
#endif
  f.close();
}
