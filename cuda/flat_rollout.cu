#include "flat_rollout.cuh"

int main(int argc, char **argv) {
  using namespace flat;
  if (argc != 4) return 2;
  int games = std::stoi(argv[3]);
  if (games <= 0 || games % batch) return 2;
  if (W > 32 && games > int(key_stride / (1200 * 32))) {
    fprintf(stderr, "Too many matches for distinct rollout keys\n");
    return 2;
  }
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetStream(handle, cudaStreamPerThread));
  Optimizer opt(model_weights);
  std::mt19937 rng;
  sets::Actor actor(handle, opt, rng);
  unsigned seed;
  checkpoint::restore(argv[1], opt, alloc<Game>(B), rng, seed, false);
  assert(opt.step == 3000 * checkpoint::steps_per_update);
  auto roots = alloc<Root>(batch);
  auto logs = alloc<Record>(batch);
  auto sim = alloc<Game>(capacity);
  auto data = alloc<Sample>(M);
  auto ids = alloc<int>(capacity), next = alloc<int>(capacity), count = alloc<int>(1);
  auto read_count = [&]() {
    int n;
    CHECK(cudaMemcpy(&n, count, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemsetAsync(count, 0, sizeof(int)));
    return n;
  };
  for (bool search : {false, true}) {
    std::mt19937 deals(20261230);
    std::ofstream out(std::string(argv[2]) + (search ? "/search.bin" : "/top1.bin"),
                      std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto start = std::chrono::steady_clock::now();
    long long plies = 0;
    for (int off = 0; off < games; off += batch) {
      Record host[batch]{};
      for (int i = 0; i < batch; i += 2) {
        std::fill_n(host[i].moves, 1200, -1);
        for (auto &deck : host[i].decks) {
          std::iota(deck, deck + 60, 0);
          std::shuffle(deck, deck + 60, deals);
        }
        for (int &coin : host[i].coins) coin = deals() & 1;
        host[i + 1] = host[i];
      }
      CHECK(cudaMemcpy(logs, host, sizeof(host), cudaMemcpyHostToDevice));
      init<<<1, batch>>>(roots, logs, off);
      do {
        encode<<<batch, 128>>>(roots, nullptr, nullptr, data, actor.input[0]);
        actor.forward(batch);
        opponent<<<batch, 32>>>(roots, logs, data, actor.output);
        encode<<<batch, 128>>>(roots, nullptr, nullptr, data, actor.input[0]);
        actor.forward(batch);
        rank_actions<<<1, batch>>>(roots, data, actor.output);
        if (search) {
          branch<false><<<dim3(batch, W / 32), 32>>>(roots, sim, ids, count, off);
          while (int n = read_count()) {
            plies += n;
            for (int j = 0; j < n; j += M) {
              int rows = std::min(M, n - j);
              encode<<<rows, 128>>>(nullptr, sim, ids + j, data, actor.input[0]);
              actor.forward(rows);
              rollout<<<rows, 32>>>(sim, ids + j, next, count, data, actor.output);
            }
            std::swap(ids, next);
          }
          verify_end<<<dim3(batch, K * W / 128), 128>>>(roots, sim);
        }
        choose<<<1, batch>>>(roots, logs, search ? sim : nullptr, count);
      } while (read_count());
      CHECK(cudaMemcpy(host, logs, sizeof(host), cudaMemcpyDeviceToHost));
      out.write(reinterpret_cast<char *>(host), sizeof(host)).flush();
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      printf("search=%d games=%d seconds=%.3f continuation_plies=%lld\n", search, off + batch, sec, plies);
      fflush(stdout);
    }
  }
}
