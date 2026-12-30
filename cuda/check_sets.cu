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
  observe<<<B, 128>>>(games, alloc<Sample>(B), actor.input[0], alloc<BF>(B * 2 * CStride));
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
  CHECK(cublasDestroy(handle));
}
