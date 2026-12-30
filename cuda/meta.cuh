#pragma once
#include <algorithm>

// One PPO update is the inner map. Probe it twice with common random
// numbers, always restoring training games, Adam state and shuffle RNG.
namespace meta {
static_assert(Models == 1 && B % 2 == 0);
constexpr int interval = 10;
constexpr float radius = .15f;

struct Result {
  int points, finished, round;
  unsigned key;
};

__global__ void reset(Game *games, Result *results, unsigned seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B) return;
  // Swap the learner's seat on the same deal in the other half.
  unsigned key = seed ^ (0x9e3779b9u * (1 + i % (B / 2)));
  if (!key) key = 1;
  results[i] = {0, 0, 0, key};
  Game &g = games[i];
  g.round = g.carry = 0;
  g.rng.state = key;
  g.deal();
}

__global__ void opponent(const Sample *s, float *z, const float *old) {
  int i = blockIdx.x, j = threadIdx.x;
  if (s[i].mover != int(i >= B / 2))
    z[96 * i + j] = old[96 * i + j];
}

__global__ void accumulate(Game *games, const Sample *s, Result *results) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= B) return;
  auto &r = results[i];
  if (r.finished) return;
  r.points += __float2int_rn(50.f * s[i].reward);
  r.finished = s[i].done;
  // Draw the same next deck even if the two policies took different
  // numbers of turns. deal() preserves the actual carry and seat rule.
  auto &g = games[i];
  if (!r.finished && g.round != r.round) {
    r.round = g.round;
    unsigned key = r.key ^ (0x85ebca6bu * r.round);
    g.rng.state = key ? key : 1;
    g.deal();
  }
}

__global__ void read_decay(const Sample *s, float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = s[i].trace_decay[s[i].mover];
}

inline void copy(Optimizer &dst, const Optimizer &src) {
  dst.step = src.step;
  CHECK(cudaMemcpy(dst.w, src.w, WStep * sizeof(float), cudaMemcpyDeviceToDevice));
  CHECK(cudaMemcpy(dst.m, src.m, WStep * sizeof(float), cudaMemcpyDeviceToDevice));
  CHECK(cudaMemcpy(dst.v, src.v, WStep * sizeof(float), cudaMemcpyDeviceToDevice));
  CHECK(cudaMemcpy(dst.bf, src.bf, BFStep * sizeof(BF), cudaMemcpyDeviceToDevice));
}

struct Trainer {
  LambdaRule rule{};
  int dims, n = 0;
  float first[6]{}, second[6]{};
  std::mt19937 random;
  Optimizer frozen{model_weights};
  Network rival;
  Game *backup = alloc<Game>(B), *eval = alloc<Game>(B);
  Sample *samples = alloc<Sample>(B);
  BF *views = alloc<BF>(2 * B * CStride);
  Result *results = alloc<Result>(B);
  float *decay = alloc<float>(N);
  Graph arena;
  std::ofstream log;

  Trainer(cublasHandle_t h, unsigned seed, float initial, const char *path)
      : random(seed ^ 0x7922fea1u),
        rival(h, frozen, 0, actor_features, 96, M, &random),
        log(std::string(path) + ".lambda.csv") {
    const char *setting = std::getenv("META_LAMBDA");
    std::string mode = setting ? setting : "";
    checkpoint::check(mode == "global" || mode == "progress" || mode == "state",
                      "invalid META_LAMBDA");
    rule.mode = mode == "global" ? 1 : mode == "progress" ? 2 : 3;
    dims = rule.mode == 3 ? 6 : rule.mode;
    checkpoint::check(initial > 0 && initial < 1 && log.good(), "meta init");
    rule.theta[0] = logf(initial / (1 - initial));
    fprintf(stderr, "meta_lambda=%s interval=%d radius=%g games=%d\n",
            mode.c_str(), interval, radius, B);
    log.precision(9);
    log << "update,mean,min,max,plus,minus,intercept,x1,x2,x3,x4,x5\n";
  }

  double score(Network &actor, unsigned seed) {
    reset<<<blocks(B), 256>>>(eval, results, seed);
    for (int t = 0; t < 1200; t += 32) {
      arena.run([&] {
        for (int j = 0; j < 32; ++j) {
          observe<<<B, 128>>>(eval, samples, actor.input[0], views);
          actor.forward(B);
          rival.forward(B, actor.input[0]);
          opponent<<<B, 96>>>(samples, actor.output, rival.output);
          act<<<B, 32>>>(eval, samples, actor.output);
          accumulate<<<blocks(B), 256>>>(eval, samples, results);
        }
      });
      if (t + 32 < 132) continue;
      Result host[B];
      CHECK(cudaMemcpy(host, results, sizeof(host), cudaMemcpyDeviceToHost));
      int total = 0, count = 0;
      for (int i = 0; i < B; ++i) {
        count += host[i].finished;
        total += (i < B / 2 ? 1 : -1) * host[i].points;
      }
      if (count == B) return double(total) / B;
    }
    throw std::runtime_error("incomplete meta evaluation");
  }

  template <class F>
  void run(int u, int horizon, Game *games, Sample *data, std::mt19937 &shuffle,
           Network &actor, F train) {
    rule.progress = float(u - 1) / std::max(1, horizon - 1);
    if (u % interval) {
      CHECK(cudaMemcpyToSymbol(lambda_rule, &rule, sizeof(rule)));
      train();
      return;
    }
    auto saved_rng = shuffle;
    copy(frozen, actor.opt);
    CHECK(cudaMemcpy(backup, games, B * sizeof(Game), cudaMemcpyDeviceToDevice));
    float direction[6]{};
    for (int j = 0; j < dims; ++j)
      direction[j] = (random() & 1) ? 1.f : -1.f;
    unsigned seed = random();
    auto probe = [&](float sign) {
      auto trial = rule;
      for (int j = 0; j < dims; ++j)
        trial.theta[j] += sign * radius * direction[j];
      CHECK(cudaMemcpyToSymbol(lambda_rule, &trial, sizeof(trial)));
      train();
      double value = score(actor, seed);
      copy(actor.opt, frozen);
      shuffle = saved_rng;
      CHECK(cudaMemcpy(games, backup, B * sizeof(Game), cudaMemcpyDeviceToDevice));
      return value;
    };
    double plus = probe(1), minus = probe(-1);
    ++n;
    for (int j = 0; j < dims; ++j) {
      float grad = (plus - minus) * direction[j] / (2 * radius);
      first[j] = .9f * first[j] + .1f * grad;
      second[j] = .999f * second[j] + .001f * grad * grad;
      float m = first[j] / (1 - powf(.9f, n));
      float v = second[j] / (1 - powf(.999f, n));
      rule.theta[j] += .04f * m / (sqrtf(v) + 1e-8f);
    }
    CHECK(cudaMemcpyToSymbol(lambda_rule, &rule, sizeof(rule)));
    train();
    read_decay<<<blocks(N), 256>>>(data, decay);
    std::vector<float> host(N);
    CHECK(cudaMemcpy(host.data(), decay, N * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0;
    for (float val : host) sum += val;
    auto range = std::minmax_element(host.begin(), host.end());
    log << u << ',' << sum / N << ',' << *range.first << ',' << *range.second
        << ',' << plus << ',' << minus;
    for (float x : rule.theta) log << ',' << x;
    log << std::endl;
    checkpoint::check(log.good(), "meta log");
  }
};
} // namespace meta
