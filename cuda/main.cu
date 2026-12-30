#include "checkpoint.cuh"
#ifdef PPO_SETS
#include "sets.cuh"
#endif
#ifdef PPO_CUPTI
extern "C" void begin_trace();
extern "C" void end_trace();
#endif
#include "attention.cuh"
#ifdef PPO_RESTARTS
#include "restarts.cuh"
#endif
#ifdef PPO_BIDI
#include "bidi.cuh"
#ifdef BIDI_VALUE
#include "bidi_value.cuh"
#endif
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

struct TraceRow {
  int action;
  unsigned char mask[96];
  float views[1362];
};
struct Trace {
  int orders[180], coins[3];
};
static_assert(sizeof(TraceRow) == 5548);
__global__ void replay(const Trace *trace, const TraceRow *rows, int n,
                       int expected, int *result) {
  __shared__ Game g;
  __shared__ float views[2][681];
  __shared__ unsigned char mask[96];
  int tid = threadIdx.x;
  if (!tid) {
    g.round = g.carry = 0;
    g.deal(trace->orders, trace->coins[0]);
    result[0] = -1;
  }
  __syncthreads();
  for (int t = 0; t < n; t++) {
    const auto &r = rows[t];
    if (tid < 32)
      g.legal(mask);
    g.observe(views);
    if (!tid) {
      result[0] = t;
      int j = 0;
      while (j < 96 && mask[j] == r.mask[j])
        j++;
      while (j >= 96 && j < 1458 &&
             fabsf(views[(j - 96) / 681][(j - 96) % 681] - r.views[j - 96]) <
                 1e-6f)
        j++;
      result[1] = j;
      if (j == 1458 && r.action >= 0 && r.action < 96 && mask[r.action]) {
        bool end = g.play(r.action);
        if (end) {
          g.carry += g.margin;
          if (++g.round < 3)
            g.deal(trace->orders + 60 * g.round, trace->coins[g.round]);
        }
        if (t + 1 == n ? g.round == 3 && g.carry == expected : g.round < 3)
          result[0] = -1;
      }
    }
    __syncthreads();
    if (result[0] != -1)
      return;
    __syncthreads();
  }
}
int test(const char *path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  long size = long(f.tellg()) - long(sizeof(Trace)) - 4;
  if (size <= 0 || size % sizeof(TraceRow) || size > 1200 * sizeof(TraceRow))
    return 2;
  int n = size / sizeof(TraceRow), expected;
  f.seekg(0);
  Trace h;
  std::vector<TraceRow> rows(n);
  f.read((char *)&h, sizeof(h));
  f.read((char *)rows.data(), size);
  f.read((char *)&expected, 4);
  if (!f)
    return 2;
  auto trace = alloc<Trace>(1);
  auto data = alloc<TraceRow>(n);
  auto result = alloc<int>(2);
  CHECK(cudaMemcpy(trace, &h, sizeof(h), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(data, rows.data(), size, cudaMemcpyHostToDevice));
  replay<<<1, 128>>>(trace, data, n, expected, result);
  int out[2];
  CHECK(cudaMemcpy(out, result, sizeof(out), cudaMemcpyDeviceToHost));
  if (out[0] != -1) {
    fprintf(stderr, "mismatch ply=%d field=%d\n", out[0], out[1]);
    return 1;
  }
  printf("JAX replay passed: %d plies, margin %d\n", n, expected);
  return 0;
}
// Capture once per fixed sequence. Data and weights change in place.
struct Graph {
#ifdef PPO_TRACE
  trace::Trace outputs;
#endif
  Graph() = default;
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;
  cudaGraphExec_t exec = nullptr;
  template <class F> void run(F enqueue) {
    if (!exec) {
#ifdef PPO_TRACE
      trace::active = &outputs;
#endif
      CHECK(cudaStreamBeginCapture(cudaStreamPerThread,
                                   cudaStreamCaptureModeGlobal));
      enqueue();
      cudaGraph_t graph;
      CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
      CHECK(cudaGraphInstantiate(&exec, graph, 0));
      CHECK(cudaGraphDestroy(graph));
    }
    CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
  }
  ~Graph() {
    if (exec)
      cudaGraphExecDestroy(exec);
  }
};

// During graph capture, split independent networks after gather and loss.
// Rejoin before loss and the shared gradient norm. Rollouts stay sequential.
struct UpdateStreams {
#if defined(PPO_PURE) && !defined(PPO_TRACE)
  cudaStream_t stream;
  cudaEvent_t ready, done;
  cublasHandle_t handle;

  UpdateStreams() {
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    CHECK(cublasCreate(&handle));
    CHECK(cublasSetStream(handle, stream));
  }
  UpdateStreams(const UpdateStreams &) = delete;
  UpdateStreams &operator=(const UpdateStreams &) = delete;
  ~UpdateStreams() {
    cublasDestroy(handle);
    cudaEventDestroy(ready);
    cudaEventDestroy(done);
    cudaStreamDestroy(stream);
  }
  template <class A, class C> void run(Network &critic, A policy, C value) {
    CHECK(cudaEventRecord(ready, cudaStreamPerThread));
    CHECK(cudaStreamWaitEvent(stream, ready, 0));
    policy();
    std::swap(critic.handle, handle);
    std::swap(critic.stream, stream);
    value();
    std::swap(critic.stream, stream);
    std::swap(critic.handle, handle);
    CHECK(cudaEventRecord(done, stream));
    CHECK(cudaStreamWaitEvent(cudaStreamPerThread, done, 0));
  }
#else
  template <class V, class A, class C> void run(V &, A policy, C value) {
    policy();
    value();
  }
#endif
};

#ifdef PPO_META
#include "meta.cuh"
#endif
int main(int argc, char **argv) try {
  if (argc == 3 && std::string(argv[1]) == "--verify")
    return test(argv[2]);
  bool legacy = argc == 6 && std::string(argv[4]) == "--warm-start";
  bool resume = argc == 6 && std::string(argv[4]) == "--resume";
  if (argc != 4 && !legacy && !resume) {
    fprintf(stderr, "usage: train ADDITIONAL_UPDATES SEED OUTPUT [--resume "
                    "FILE | --warm-start FILE]\n");
    return 2;
  }
  int updates = std::stoi(argv[1]);
  auto first_seed = std::stoul(argv[2]);
  const char *same = std::getenv("SAME_SEED");
  const unsigned stride = (same && std::string(same) == "1") ? 0 : 1;
  checkpoint::check(first_seed <= std::numeric_limits<unsigned>::max() -
                                      (Models - 1) * stride,
                    "seed overflow");
  unsigned seed = first_seed;
  auto model_seed = [&](int i) { return seed + i * stride; };
  auto read_values = [](const char *name, float (&out)[Models], float fallback,
                        bool allow_zero) {
    const char *list = std::getenv(name);
    std::istringstream values(list ? list : "");
    for (int i = 0; i < Models; i++) {
      out[i] = fallback;
      if (!list || !*list)
        continue;
      if (i)
        checkpoint::check(values.get() == ',', name);
      checkpoint::check(bool(values >> out[i]) && std::isfinite(out[i]) &&
                            (allow_zero ? out[i] >= 0 : out[i] > 0), name);
    }
    checkpoint::check(values.peek() == EOF, name);
  };
  float rates[Models], entropy[Models], lambdas[Models];
  read_values("LEARNING_RATES", rates, .0003f, false);
  read_values("ENTROPY_COEFS", entropy, .01f, true);
  read_values("GAE_LAMBDAS", lambdas, .97f, true);
  float gamma = 1.f;
  if (const char *arg = std::getenv("PPO_GAMMA")) {
    std::istringstream value(arg);
    checkpoint::check(bool(value >> gamma) && value.peek() == EOF &&
                          gamma >= 0 && gamma <= 1.01f,
                      "PPO_GAMMA must be in [0, 1.01]");
  }
  for (float lambda : lambdas)
    checkpoint::check(lambda <= 1.f, "GAE_LAMBDAS must be in [0, 1]");
#ifdef PPO_BEST_FINISH
  fprintf(stderr, "best_finish=1\n");
#endif
#ifdef PPO_OPENING_PENALTY
  float penalties[Models];
  read_values("OPENING_PENALTIES", penalties, 0.f, true);
  const char *fade_env = std::getenv("PENALTY_FADE");
  bool fade = fade_env && std::string(fade_env) == "1";
#endif
#ifdef PPO_OPENING_LIMITS
  int limits[Models];
  const char *limit_list = std::getenv("OPENING_LIMITS");
  std::istringstream input_limits(limit_list ? limit_list : "");
  for (int i = 0; i < Models; ++i) {
    if (i)
      checkpoint::check(input_limits.get() == ',', "OPENING_LIMITS");
    checkpoint::check(bool(input_limits >> limits[i]) && limits[i] >= 1 && limits[i] <= 5,
                      "OPENING_LIMITS must have one integer (1..5) per model");
    fprintf(stderr, "model=%d opening_limit=%d\n", i, limits[i]);
  }
  checkpoint::check(input_limits.peek() == EOF, "extra OPENING_LIMITS");
  CHECK(cudaMemcpyToSymbol(opening_limits, limits, sizeof(limits)));
#endif
  CHECK(cudaMemcpyToSymbol(learning_rates, rates, sizeof(rates)));
  CHECK(cudaMemcpyToSymbol(entropy_coefs, entropy, sizeof(entropy)));
  CHECK(cudaMemcpyToSymbol(gae_lambdas, lambdas, sizeof(lambdas)));
  if (updates < 1)
    return 2;
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetStream(handle, cudaStreamPerThread));
  std::mt19937 rng[Models];
  checkpoint::check(Models == 1 || !(resume || legacy),
                    "batch requires fresh runs");
#ifdef PPO_TRACE
  static_assert(Models == 1, "trace individual models separately");
#endif
  for (int i = 0; i < Models; i++)
    rng[i].seed(model_seed(i));
#ifdef PPO_SETS
  constexpr int nw = model_weights;
  Optimizer opt(nw);
  sets::Actor actor(handle, opt, rng[0]);
  Network critic(handle, opt, sets_weights, 681, 1, 2 * M, rng, 2 * N * CStride);
  fprintf(stderr, "deep_sets=%d actor_parameters=%d sets_kernel=%d\n", PPO_SETS, sets_weights, SETS_KERNEL);
  if constexpr (sets::auxiliary) fprintf(stderr, "sets_bonus_weight=%d\n", SETS_BONUS_WEIGHT);
#elif defined(PPO_BIDI)
  checkpoint::check(!legacy, "bidi requires a full transformer checkpoint");
  constexpr int nw = model_weights;
  Optimizer opt(nw);
  bidi::Actor actor(handle, opt, rng[0]);
  fprintf(stderr,
          "bidi=%s actor_parameters=%d depth=%d repeat=%d width=%d ff=%d "
          "max_layers=%d\n",
          bidi::fused ? "fused" : "original", bidi_weights, bidi::depth,
          bidi::repeats, bidi::width, bidi::ff, bidi::max_layers);
#ifdef BIDI_VALUE
  bidi::Value critic(handle, opt, rng[0]);
  fprintf(stderr, "critic=transformer critic_parameters=%d\n", value_weights);
#else
  Network critic(handle, opt, bidi_weights, 681, 1, 2 * M, rng,
                 2 * N * CStride);
#endif
#else
  constexpr int na = weights(actor_features, actor_outputs), nw = model_weights;
  static_assert(base_weights == 1706593 + (actor_features - 501) * H +
                                    (actor_outputs - 96) * (H + 1));
  Optimizer opt(nw);
  Network actor(handle, opt, 0, actor_features, actor_outputs, M, rng),
      critic(handle, opt, na, 681, 1, 2 * M, rng, 2 * N * CStride);
#endif
  ActiveHead head;
#if PPO_CARD_HEAD == 5
  float *draw_prob = alloc<float>(Models * M * 96);
#endif
#ifdef PPO_CARD_ID
  static_assert(!use_cards && actor_features == 501);
  float *policy = alloc<float>(Models * M * 96);
  float *policy_grad = alloc<float>(Models * M * 96);
  fprintf(stderr, "actor_outputs=%d actor_parameters=%d\n", actor_outputs, na);
#else
  float *policy = actor.output;
  float *policy_grad = actor.output_grad;
#endif
#ifdef PPO_CARD_INPUT
  fprintf(stderr, "actor_features=%d extra_parameters=%d\n", actor_features, 128 * H);
#endif
  if constexpr (use_cards) {
    head.init(opt, rng);
    fprintf(stderr, "card_head=%s parameters=%d\n",
            suit_heads == 2 ? "expedition+draw" : suit_heads == 1 ? "expedition" :
            PPO_CARD_HEAD == 5 ? "split" : use_attention ? "attention" :
            (card_copies == 8 ? "unshared" : card_dim == 49 ? "raw" : "context"),
            head_weights);
  }
#ifdef PPO_RESTARTS
  auto bank = alloc<restarts::Bank>(1);
  if (resume)
    restarts::restore(argv[5], bank);
#endif
  auto games = alloc<Game>(Models * B);
  auto data = alloc<Sample>(Models * N);
  auto views = alloc<BF>(Models * 2 * N * CStride);
  Permutation permutation;
  auto losses = alloc<float>(Models * M);
  auto matches = alloc<int>(Models);
  if (resume || legacy) {
    checkpoint::check(std::string(argv[3]) != argv[5],
                      "use a separate output checkpoint");
    checkpoint::restore(argv[5], opt, games, rng[0], seed, legacy);
  } else
    for (int i = 0; i < Models; i++)
      init_games<<<blocks(B), 256>>>(games + i * B, model_seed(i));
  cast_bf<true><<<grid_for(blocks(nw)), 256>>>(opt.w, opt.bf, nw);
  const int completed_updates = opt.step / checkpoint::steps_per_update;
  checkpoint::check(updates <= std::numeric_limits<int>::max() /
                                       checkpoint::steps_per_update -
                                   completed_updates,
                    "step overflow");
  const char *interval = std::getenv("SAVE_EVERY");
  const int every = interval ? std::stoi(interval) : 0;
  checkpoint::check(every >= 0, "SAVE_EVERY must be nonnegative");
  CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < Models; i++)
    fprintf(stderr, "model=%d seed=%u learning_rate=%.9g entropy_coef=%.9g gae_lambda=%.9g\n",
            i, model_seed(i), rates[i], entropy[i], lambdas[i]);
  fprintf(stderr, "gamma=%.9g\n", gamma);
  UpdateStreams streams;
#ifdef BIDI_VARIABLE
  Graph rollouts[3], epochs[3];
#else
  Graph rollout, epoch;
#endif
#ifdef PPO_TRACE
  FILE *out = fopen((std::string(argv[3]) + ".trace.tsv").c_str(), "w");
  if (!out) {
    perror("trace");
    return 1;
  }
#endif
  static_assert(N % M == 0);
  constexpr int batches = N / M;
  float2 *corrections = alloc<float2>(batches);
#ifdef PPO_META
  checkpoint::check(!resume && !legacy, "meta training requires a fresh start");
  meta::Trainer controller(handle, seed, lambdas[0], argv[3]);
#endif
  auto save = [&](const std::string &path) {
#ifdef PPO_RESTARTS
    restarts::save(path, bank);
#endif
    for (int i = 0; i < Models; i++) {
      auto suffix = Models == 1 ? std::string() : "." + std::to_string(i);
      checkpoint::save(path + suffix, opt.slice(i), games + i * B, rng[i],
                       model_seed(i));
    }
  };
  for (int u = 1; u <= updates; u++) {
#ifdef BIDI_VARIABLE
    // Every three PPO updates visit 1, 2 and 3 repetitions once. Keep the
    // behavior policy and all four PPO passes at exactly the same depth.
    // Use the global update index to preserve the schedule across resumes.
    const int iteration = completed_updates + u - 1;
    const unsigned cycle = iteration / 3;
    const int phase = iteration % 3;
    const unsigned code = (cycle * 2654435761u + 0x9137abedu) >> 16;
    const int mode = (int(code % 3) + (code & 8 ? 2 : 1) * phase) % 3;
    actor.active = (mode + 1) * bidi::depth;
    auto &rollout = rollouts[mode];
    auto &epoch = epochs[mode];
#endif
#ifdef PPO_CUPTI
    if (u == 3 && std::getenv("PROFILE_PPO"))
      begin_trace();
#endif
    auto start = std::chrono::steady_clock::now();
#ifdef PPO_OPENING_PENALTY
    // Update outside graph capture so replay uses the current global step.
    const int update = completed_updates + u;
    float coeff[Models];
    for (int i = 0; i < Models; ++i) {
      coeff[i] = penalties[i] * penalty_scale(update, fade);
      if (u == 1 || u == updates || update % 125 == 0 || update == 501 || update == 749)
        fprintf(stderr, "model=%d penalty_update=%d coefficient=%.8g fade=%d\n",
                i, update, coeff[i], int(fade));
    }
    CHECK(cudaMemcpyToSymbol(opening_penalty, coeff, sizeof(coeff)));
#endif
#ifdef PPO_META
    controller.run(u, updates, games, data, rng[0], actor, [&] {
#endif
    rollout.run([&] {
      // Critic predictions never affect the move. Batch eight turns together
      // and feed the saved observations directly to the training-size GEMMs.
      constexpr int turns = M / B;
      static_assert(T % turns == 0);

      for (int t = 0; t < T; t++) {
        TRACE_AT(t);
        auto s = data + t * B;
        observe<<<grid_for(B), 128>>>(games, s, actor.input[0],
                                      views + t * B * 2 * CStride,
                                      use_cards ? head.context + t * B * context_dim : nullptr);
        TRACE_BUF("observe.sample", s, B);
        TRACE_BUF("observe.actor", actor.input[0], B * AStride);
        TRACE_BUF("observe.critic", views + t * B * 2 * CStride,
                  B * 2 * CStride);
        actor.forward(B);
#if PPO_CARD_HEAD == 5
        cards::conditional_draw<B><<<grid_for(B * 16 / 128), 128>>>(policy, s, nullptr, nullptr);
#endif
#if !defined(PPO_BIDI) && !defined(PPO_SETS)
        if constexpr (use_cards)
          head.apply(actor, t);
#endif
#ifdef PPO_CARD_ID
        card_id_map<false><<<grid_for(B), 96>>>(s, nullptr, actor.output, policy);
#endif
        act<<<grid_for(B), 32>>>(games, s, policy);
#ifdef PPO_RESTARTS
        restarts::collect<<<restarts::buckets, 32>>>(games, bank, t);
        restarts::reset<<<B - restarts::regular, 32>>>(games, s, bank);
#endif
        TRACE_BUF("act.games", games, B);
        TRACE_BUF("act.sample", s, B);
      }
      for (int t = 0; t < T; t += turns) {
        TRACE_AT(t);
        auto saved = views + t * B * 2 * CStride;
        store_values<<<grid_for(blocks(M)), 256>>>(
            data + t * B, critic.forward(2 * M, saved));
        TRACE_BUF("store_values", data + t * B, M);
      }

      TRACE_AT(T);
      observe<<<grid_for(B), 128>>>(games, nullptr, nullptr, critic.input[0]);
      TRACE_BUF("bootstrap", critic.input[0], 2 * B * CStride);
      gae<<<grid_for(B / 32), 32>>>(data, critic.forward(2 * B), gamma);
      TRACE_BUF("gae", data, N);
      normalize<<<grid_for(1), 256>>>(data, matches);
      TRACE_BUF("normalize", data, N);
      TRACE_BUF("matches", matches, 1);
    });
#ifdef PPO_TRACE
    rollout.outputs.flush(out, completed_updates + u, 0);
#endif
    for (int e = 0; e < checkpoint::epochs; e++) {
      for (int i = 0; i < Models; i++)
        permutation.shuffle(rng[i](), i);
      opt.prepare_epoch<batches>(corrections);
      epoch.run([&] {
        auto order = permutation.order;
        TRACE_AT(-1);
        TRACE_BUF("keys", permutation.keys, N);
        TRACE_BUF("order", order, N);
        TRACE_BUF("corrections", corrections, batches);
        for (int k = 0; k < N; k += M) {
          TRACE_AT(k / M);
          gather<<<grid_for(M), 128>>>(data, views, order + k, actor.input[0],
                                       critic.input[0]);
          TRACE_BUF("gather.actor", actor.input[0], M * AStride);
          TRACE_BUF("gather.critic", critic.input[0], 2 * M * CStride);
          streams.run(critic, [&] {
            actor.forward(M);
#if PPO_CARD_HEAD == 5
            cards::conditional_draw<M><<<grid_for(M * 16 / 128), 128>>>(
                policy, data, order + k, draw_prob);
#endif
#if !defined(PPO_BIDI) && !defined(PPO_SETS)
            if constexpr (use_cards)
              head.train(actor, order + k);
#endif
          }, [&] { critic.forward(2 * M); });
#ifdef PPO_CARD_ID
          card_id_map<false><<<grid_for(M), 96>>>(data, order + k, actor.output, policy);
#endif
          loss<<<grid_for(M / 4), 128>>>(data, order + k, policy,
                                         critic.output, policy_grad,
                                         critic.output_grad, losses);
#ifdef PPO_CARD_ID
          CHECK(cudaMemsetAsync(actor.output_grad, 0, Models * M * actor_outputs * sizeof(float)));
          card_id_map<true><<<grid_for(M), 96>>>(data, order + k, actor.output_grad, policy_grad);
#endif
          TRACE_BUF("loss.actor", actor.output_grad, M * actor_outputs);
          TRACE_BUF("loss.critic", critic.output_grad, 2 * M);
          TRACE_BUF("loss.values", losses, M);
#if PPO_CARD_HEAD == 5
          head.gradient(actor);
          cards::draw_backward<<<grid_for(M * 16 / 128), 128>>>(policy_grad, draw_prob);
#endif
          streams.run(critic, [&] {
            actor.backward(M);
#if !defined(PPO_BIDI) && !defined(PPO_SETS)
            if constexpr (use_cards && PPO_CARD_HEAD != 5)
              head.gradient(actor);
#endif
          }, [&] { critic.backward(2 * M); });
          opt.update(corrections + k / M);
        }
      });
#ifdef PPO_TRACE
      epoch.outputs.flush(out, completed_updates + u, e + 1);
#endif
    }
#ifdef PPO_META
    });
#endif
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
#ifdef PPO_CUPTI
    if (u == 3 && std::getenv("PROFILE_PPO"))
      end_trace();
#endif
    float buffer[Models][M];
#ifdef BIDI_STATS
    if (u == 1 || (completed_updates + u) % 10 == 0)
      opt.report_blocks(completed_updates + u);
#endif
    int completed[Models];
    CHECK(cudaMemcpy(buffer, losses, sizeof(buffer), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(completed, matches, sizeof(completed),
                     cudaMemcpyDeviceToHost));
    for (int id = 0; id < Models; id++) {
      double mean = 0;
      for (float v : buffer[id])
        mean += v / M;
      if (!std::isfinite(mean))
        return 3;
      if constexpr (Models > 1)
        printf("model=%d ", id);
      printf("update=%d steps=%d matches=%d last_loss=%.8g seconds=%.5f "
             "actions_per_second=%.0f\n",
             completed_updates + u, opt.step, completed[id], mean, seconds,
             Models * N / seconds);
    }
    if (u == 2) {
      size_t free, total;
      CHECK(cudaMemGetInfo(&free, &total));
      fprintf(stderr, "models=%d used_mib=%zu\n", Models, (total - free) >> 20);
    }
    fflush(stdout);
    if (every && u < updates && (completed_updates + u) % every == 0)
      save(std::string(argv[3]) + ".update" +
           std::to_string(completed_updates + u));
  }
#ifdef PPO_TRACE
  if (fclose(out) != 0)
    return 1;
#endif
  save(argv[3]);
  CHECK(cublasDestroy(handle));
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "train: %s\n", e.what());
  return 1;
}
