// Compare the trained CUDA actor on live checkpoint games to JAX.
#include "checkpoint.cuh"
#include "sets.cuh"

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetStream(handle, cudaStreamPerThread));
  Optimizer opt(model_weights);
  std::mt19937 rng;
  sets::Actor actor(handle, opt, rng);
  auto games = alloc<Game>(B);
  unsigned seed;
  checkpoint::restore(argv[1], opt, games, rng, seed, false);
  cast_bf<true><<<blocks(model_weights), 256>>>(opt.w, opt.bf, model_weights);
  auto data = alloc<Sample>(B);
  observe<<<B, 128>>>(games, data, actor.input[0], alloc<BF>(B * 2 * CStride));
  actor.forward(B);
  std::vector<float> dz(B * 96);
  for (float &v : dz) v = (int(rng() % 201) - 100) / (100.f * B);
  CHECK(cudaMemcpy(actor.output_grad, dz.data(), dz.size() * sizeof(float), cudaMemcpyHostToDevice));
  actor.backward(B);
  std::ofstream out(argv[2], std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  auto dump = [&](const void *p, size_t bytes) {
    std::vector<char> data(bytes);
    CHECK(cudaMemcpy(data.data(), p, bytes, cudaMemcpyDeviceToHost));
    out.write(data.data(), bytes);
  };
  dump(actor.input[0], B * AStride * sizeof(BF));
  dump(actor.output, B * 96 * sizeof(float));
  dump(actor.output_grad, B * 96 * sizeof(float));
  dump(opt.g, sets_weights * sizeof(float));
  std::vector<Sample> samples(B);
  CHECK(cudaMemcpy(samples.data(), data, B * sizeof(Sample), cudaMemcpyDeviceToHost));
  for (const auto &row : samples) out.write(reinterpret_cast<const char *>(row.mask), 96);
  if constexpr (sets::large && !sets::mixed && !sets::split) {
    for (auto p : {actor.s0, actor.s}) dump(p, B * 5 * sets::width * sizeof(float));
    for (auto p : {actor.g1, actor.g2}) dump(p, B * sets::width * sizeof(float));
    for (auto p : {actor.h0, actor.h}) dump(p, B * 14 * sets::hidden * sizeof(float));
  }
  CHECK(cublasDestroy(handle));
}
