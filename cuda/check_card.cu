// Differential test on real mid-game states from a context-head checkpoint.
#include "attention.cuh"
#include "checkpoint.cuh"
#include <fstream>

static_assert(Models == 1 && use_cards);

__global__ void features(Game *games, float *views, float *context) {
  __shared__ float v[2][681];
  __shared__ unsigned char mask[96];
  int i = blockIdx.x;
  Game &game = games[i];
  if (threadIdx.x < 32)
    game.legal(mask, context + i * hand_dim);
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
  auto context = alloc<float>(B * hand_dim);
  features<<<B, 128>>>(games, obs, context);
  float *w = opt.w + base_weights;
  auto logits = alloc<float>(B * 96);
  if constexpr (use_attention)
    attention::forward<false><<<B, 256>>>(context, nullptr, w, logits, nullptr, nullptr, {});
  else
    cards::forward<false><<<B, 256>>>(context, nullptr, w, logits, nullptr, nullptr);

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
  cards::backward<<<cards::chunks / 4, 128>>>(dz, head.inputs, head.hidden, w, head.partial);
  cards::reduce<<<card_weights * card_copies, 256>>>(head.partial, opt.g + base_weights);
#endif

  std::ofstream f(argv[2], std::ios::binary);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  write_buffer(f, obs, B * 501);
  write_buffer(f, context, B * hand_dim);
  write_buffer(f, logits, B * 96);
  write_buffer(f, train, M * 96);
  write_buffer(f, dz, M * 96);
  write_buffer(f, opt.g + base_weights, head_weights);
  f.close();
}
