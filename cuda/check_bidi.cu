// Compare a complete CUDA actor VJP against an independent JAX reference.
// The last M - samples cotangents are zero, so we can use the real training
// shapes on the device but keep the reference small.
#include "bidi.cuh"
#ifdef BIDI_VALUE
#include "bidi_value.cuh"
#endif
#include "checkpoint.cuh"
#include <cstdio>
#include <random>
template <class T> void dump(FILE *out, T *p, int count) {
  std::vector<T> h(count);
  CHECK(cudaMemcpy(h.data(), p, sizeof(T) * count, cudaMemcpyDeviceToHost));
  if (fwrite(h.data(), sizeof(T), count, out) != size_t(count))
    std::abort();
}
int main(int argc, char **argv) {
  cublasHandle_t h;
  CHECK(cublasCreate(&h));
  CHECK(cublasSetStream(h, cudaStreamPerThread));
  Optimizer opt(model_weights);
  std::mt19937 rng(0);
  bidi::Actor actor(h, opt, rng);
#ifdef BIDI_VALUE
  bidi::Value critic(h, opt, rng);
#endif
  if (argc > 1) {
    unsigned seed = 0;
    checkpoint::restore(argv[1], opt, alloc<Game>(B), rng, seed, false);
  }
  cast_bf<true><<<blocks(model_weights), 256>>>(opt.w, opt.bf, model_weights);
  constexpr int samples = 128;
  std::vector<BF> input(M * AStride, BF(0.f));
  std::vector<float> g(samples * 96);
  std::mt19937 test(129);
  std::normal_distribution<float> noise(0, 0.1f);
  for (auto &v : g)
    v = noise(test);
  for (int b = 0; b < M; b++) {
    BF *x = input.data() + b * AStride;
    int hand = 8;
    for (int c = 0; c < 60; c++) {
      int channel = int(test() % (60 - c)) < hand ? 0 : 1 + test() % 6;
      hand -= channel == 0;
      x[c * 7 + channel] = BF(1.f);
    }
    x[420] = BF((test() % 44 + 1) / 44.f);
    x[422] = BF((test() % 400) / 400.f);
    x[454] = BF((int(test() % 301) - 150) / 75.f);
    x[464 + test() % 3] = BF(1.f);
  }
  CHECK(cudaMemcpy(actor.input[0], input.data(), input.size() * sizeof(BF),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(actor.output_grad, g.data(), g.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  actor.forward(M);
  actor.backward(M);
  auto out = fopen("vjp.bin", "wb");
  if (!out)
    return 1;
  dump(out, opt.w, bidi_weights);
  dump(out, actor.input[0], samples * AStride);
  dump(out, actor.output_grad, samples * 96);
  dump(out, actor.output, samples * 96);
  dump(out, opt.g, bidi_weights);
  fclose(out);
#ifdef BIDI_VALUE
  std::vector<BF> obs(samples * CStride);
  for (auto &z : obs)
    z = BF(noise(test));
  CHECK(cudaMemcpy(critic.input[0], obs.data(), obs.size() * sizeof(BF),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(critic.output_grad, g.data(), samples * sizeof(float),
                   cudaMemcpyHostToDevice));
  critic.forward(2 * M);
  critic.backward(2 * M);
  auto value = fopen("value.bin", "wb");
  if (!value)
    return 1;
  dump(value, opt.w + bidi_weights, value_weights);
  dump(value, critic.input[0], samples * CStride);
  dump(value, critic.output_grad, samples);
  dump(value, critic.output, samples);
  dump(value, opt.g + bidi_weights, value_weights);
  fclose(value);
#endif
#ifdef BIDI_SPLIT_CLIP
  // The actor ends halfway through a 256-element reduction tile. Check both
  // sides of the boundary and verify that an inactive slab is never rescaled.
  std::vector<float> grads(model_weights);
  for (int side = 0; side < 2; ++side) {
    grads[bidi_weights - 1] = side ? .25f : 2.f;
    grads[bidi_weights] = side ? 2.f : .25f;
    CHECK(cudaMemcpy(opt.g, grads.data(), model_weights * sizeof(float),
                     cudaMemcpyHostToDevice));
    auto correction = alloc<float2>(1);
    opt.prepare_epoch<1>(correction);
    opt.update(correction);
    float stats[4];
    CHECK(cudaMemcpy(stats, opt.split, sizeof(stats), cudaMemcpyDeviceToHost));
    if (stats[side] != .25f || stats[1 - side] != 1.f ||
        stats[side + 2] != 2.f || stats[3 - side] != .25f)
      return 2;
    CHECK(cudaFree(correction));
  }
#endif
  CHECK(cublasDestroy(h));
}
