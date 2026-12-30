// Score nested flat rollout budgets on shuffled v1 queries, without a match log.
#define FLAT_WORLDS 512
#include "flat_rollout.cuh"

namespace flat {
struct Query {
  float obs[501];
  int carry;
  unsigned char mask[96];
};
struct Answer {
  int candidates[K], sums[3][K];
};
static_assert(sizeof(Query) == 2104 && sizeof(Answer) == 64);

__global__ void restore_view(const Query *queries, Root *roots) {
  int i = threadIdx.x;
  auto &q = queries[i];
  Game g{};
  g.turn = i & 1;
  int sign = 1 - 2 * g.turn;
  g.ptr = 60 - __float2int_rn(q.obs[420] * 44);
  g.steps = __float2int_rn(q.obs[422] * 400);
  g.carry = sign * q.carry;
  g.round = int(q.obs[465]) + 2 * int(q.obs[466]);
  int tops[5] = {-1,-1,-1,-1,-1};
  for (int id = 0; id < 60; id++) {
    int c = id / 12;
    const float *x = q.obs + 7 * id;
    if (x[0]) {
      // The mover does not see which of their cards the opponent remembers.
      g.loc[id] = 1 + g.turn;
    } else if (x[1] || x[2]) {
      int seat = g.turn ^ int(x[2]);
      g.loc[id] = 3 + seat;
      auto &col = g.cols[seat][c];
      col.len++;
      if (id % 12 < 3) col.wagers++;
      else {
        col.top = id % 12 - 1;
        col.sum += col.top;
      }
    } else if (x[3] || x[4]) {
      g.loc[id] = 5;
      if (x[3]) tops[c] = id;
      else g.pile[c][g.size[c]++] = id;
    } else if (x[5]) {
      g.loc[id] = 2 - g.turn;
      g.pub[id] = 1;
    } else assert(x[6]);
  }
  for (int c = 0; c < 5; c++) {
    if (tops[c] >= 0) g.pile[c][g.size[c]++] = tops[c];
    g.margin += g.cols[0][c].score() - g.cols[1][c].score();
  }
  // Placeholder completion for the encoder only. branch() resamples from scratch.
  roots[i].g = sample_world(g, 1);
}

__global__ void check_view(const Query *queries, Root *roots, Sample *data, BF *input) {
  int i = blockIdx.x, t = threadIdx.x;
  const Game &g = roots[i].g;
  const Query &q = queries[i];
  if (t < 32) g.legal(data[i].mask);
  __shared__ float views[2][681];
  g.observe(views);
  if (t < 96) {
    bool legal = data[i].mask[t];
    assert(q.mask[t] == legal || (g.ptr == 59 && t % 6 != 0 && !q.mask[t]));
    data[i].mask[t] = q.mask[t];
  }
  for (int j = t; j < 501; j += 128) {
    assert(fabsf(views[g.turn][j] - q.obs[j]) < 1e-5f);
    input[i * AStride + j] = BF(q.obs[j]);
  }
}

__global__ void prefix_scores(Root *roots, Game *sim, Answer *out) {
  int i = blockIdx.x, k = threadIdx.x;
  out[i].candidates[k] = roots[i].actions[k];
  int sum = 0, index = 0;
  for (int w = 0; w < W; w++) {
    sum += sim[(i * K + k) * W + w].margin * (1 - 2 * (i & 1));
    if (w == 31 || w == 127 || w == 511) out[i].sums[index++][k] = sum;
  }
}
} // namespace flat

int main(int argc, char **argv) {
  using namespace flat;
  if (argc != 6) return 2;
  int begin = std::stoi(argv[4]), end = std::stoi(argv[5]);
  if (begin < 0 || end <= begin || end > int(key_stride / 32)) return 2;
  std::ifstream in(argv[2], std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  in.seekg(begin * sizeof(Query));
  std::ofstream out(argv[3], std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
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
  auto sim = alloc<Game>(capacity);
  auto data = alloc<Sample>(M);
  auto ids = alloc<int>(capacity), next = alloc<int>(capacity), count = alloc<int>(1);
  auto read_count = [&]() {
    int n;
    CHECK(cudaMemcpy(&n, count, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemsetAsync(count, 0, sizeof(int)));
    return n;
  };
  auto queries = alloc<Query>(batch);
  auto answers = alloc<Answer>(batch);
  auto start = std::chrono::steady_clock::now();
  long long plies = 0;
  for (int off = begin; off < end; off += batch) {
    Query host[batch];
    int nrows = std::min(batch, end-off);
    in.read(reinterpret_cast<char *>(host), sizeof(Query) * nrows);
    std::fill(host + nrows, host + batch, host[0]);
    CHECK(cudaMemcpy(queries, host, sizeof(host), cudaMemcpyHostToDevice));
    restore_view<<<1,batch>>>(queries, roots);
    check_view<<<batch,128>>>(queries, roots, data, actor.input[0]);
    actor.forward(batch);
    rank_actions<<<1,batch>>>(roots, data, actor.output);
    branch<true><<<dim3(batch, W/32),32>>>(roots, sim, ids, count, off);
    while (int n = read_count()) {
      plies += n;
      for (int j = 0; j < n; j += M) {
        int rows = std::min(M, n-j);
        encode<<<rows,128>>>(nullptr, sim, ids+j, data, actor.input[0]);
        actor.forward(rows);
        rollout<<<rows,32>>>(sim, ids+j, next, count, data, actor.output);
      }
      std::swap(ids, next);
    }
    verify_end<<<dim3(batch,K*W/128),128>>>(roots, sim);
    prefix_scores<<<batch,K>>>(roots, sim, answers);
    Answer result[batch];
    CHECK(cudaMemcpy(result, answers, sizeof(result), cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<char *>(result), nrows*sizeof(Answer)).flush();
    if ((off-begin) % 512 == 0 || off+nrows == end) {
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      printf("rows=%d/%d seconds=%.3f plies=%lld\n", off+nrows-begin, end-begin, sec, plies);
      fflush(stdout);
    }
  }
}
