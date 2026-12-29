// Single-model adapter. Game simulation, sampling, GAE and shuffling stay on
// CUDA. The three FP32 slabs are owned here and borrowed by tinygrad via
// from_blob.
#include "../checkpoint.cuh"

namespace {
static_assert(B == 512 && T == 256 && M == 4096 && Models == 1);
static_assert(AStride == 512 && CStride == 688 && model_weights == 1706593);
Game *games;
Sample *samples;
BF *views, *actor_x, *critic_x;
float *batch, *adam_correction;
int *matches;
Optimizer *state;
Permutation *perm;
std::mt19937 rng;
unsigned seed;

__global__ void labels(const Sample *data, const int *order, float *dst) {
  int i = blockIdx.x, j = threadIdx.x;
  auto &s = data[order[i]];
  auto row = dst + i * 101;
  if (j < 96)
    row[j] = s.mask[j];
  if (!j) {
    row[96] = s.action;
    row[97] = s.logp;
    row[98] = s.adv;
    row[99] = s.target[0];
    row[100] = s.target[1];
  }
}

void sync_cuda() {
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
}
} // namespace

extern "C" int setup(unsigned initial, float lambda, const char *resume,
                     void **out) try {
  seed = initial;
  rng.seed(seed);
  games = alloc<Game>(B);
  samples = alloc<Sample>(N);
  views = alloc<BF>(2 * (N + B) * CStride);
  actor_x = alloc<BF>(M * AStride);
  critic_x = alloc<BF>(2 * M * CStride);
  batch = alloc<float>(M * 101);
  matches = alloc<int>(1);
  perm = new Permutation;
  state = new Optimizer(model_weights);
  CHECK(cudaMemcpyToSymbol(gae_lambdas, &lambda, sizeof(float)));
  if (resume) {
    checkpoint::restore(resume, *state, games, rng, seed, false);
  } else {
    // Match the native MLP initialization and host shuffle RNG exactly.
    int off = 0;
    for (int width : {501, 681}) {
      int d = width;
      for (int e : {512, 512, 512, width == 501 ? 96 : 1}) {
        std::normal_distribution<float> normal(0, 1 / sqrtf(d));
        std::vector<float> w(d * e);
        for (auto &x : w)
          x = normal(rng);
        CHECK(cudaMemcpy(state->w + off, w.data(), w.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        off += d * e + e;
        d = e;
      }
    }
    checkpoint::check(off == model_weights, "wrong layout");
    init_games<<<blocks(B), 256>>>(games, seed);
  }
  sync_cuda();
  out[0] = state->w;
  out[1] = state->m;
  out[2] = state->v;
  out[3] = actor_x;
  out[4] = critic_x;
  out[5] = batch;
  adam_correction = alloc<float>(2);
  out[6] = adam_correction;
  return state->step;
} catch (const std::exception &e) {
  fprintf(stderr, "setup: %s\n", e.what());
  return -1;
}

extern "C" void see(int t) {
  observe<<<B, 128>>>(games, t == T ? nullptr : samples + t * B,
                      t == T ? nullptr : actor_x, views + 2 * t * B * CStride);
  sync_cuda();
}
extern "C" void play_turn(int t, const float *logits) {
  sync_cuda();
  act<<<B, 32>>>(games, samples + t * B, logits);
  sync_cuda();
}
extern "C" void value_input(int start, int n) {
  CHECK(cudaMemcpy(critic_x, views + 2 * start * CStride,
                   2 * n * CStride * sizeof(BF), cudaMemcpyDeviceToDevice));
  sync_cuda();
}
extern "C" void values(int start, const float *pred) {
  sync_cuda();
  store_values<<<blocks(M), 256>>>(samples + start, pred);
  sync_cuda();
}
extern "C" int advantages(const float *last) {
  sync_cuda();
  gae<<<B / 32, 32>>>(samples, last);
  normalize<<<1, 256>>>(samples, matches);
  int count;
  CHECK(cudaMemcpy(&count, matches, sizeof(count), cudaMemcpyDeviceToHost));
  return count;
}
extern "C" void minibatch(int k, const float *host) {
  sync_cuda();
  if (host)
    CHECK(cudaMemcpy(adam_correction, host, 2 * sizeof(float), cudaMemcpyHostToDevice));
  if (!k)
    perm->shuffle(rng());
  gather<<<M, 128>>>(samples, views, perm->order + k, actor_x, critic_x);
  labels<<<M, 96>>>(samples, perm->order + k, batch);
  sync_cuda();
}
// Test only, after minibatch(0). Use the same logits and targets in both
// implementations.
extern "C" void reference_loss(const float *z, const float *v, float *host) {
  sync_cuda();
  float beta = .01f;
  CHECK(cudaMemcpyToSymbol(entropy_coefs, &beta, sizeof(beta)));
  float *out = alloc<float>(M * 99);
  loss<<<M / 4, 128>>>(samples, perm->order, z, v, out, out + 96 * M,
                       out + 98 * M);
  CHECK(cudaMemcpy(host, out, M * 99 * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(out));
}
extern "C" int save_state(const char *path, int step) try {
  sync_cuda();
  state->step = step;
  checkpoint::save(path, *state, games, rng, seed);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "save: %s\n", e.what());
  return -1;
}
