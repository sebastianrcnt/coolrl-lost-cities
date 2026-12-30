// One public position at a time from the LAN server. Seat zero is the actor.
#define FLAT_WORLDS 512
#define FLAT_STOCK 10
#include "flat_rollout.cuh"

namespace flat {
__global__ void complete(Root *roots) {
  Game &g = roots->g;
  for (int c = 0; c < 5; c++)
    g.margin += g.cols[0][c].score() - g.cols[1][c].score();
  g = sample_world(g, 1);
}

__global__ void decision(const Root *root, const Game *sim, int *answer) {
  int best = 0, high = INT_MIN;
  if (sim) {
    for (int k = 0; k < K; k++) {
      int sum = 0;
      for (int w = 0; w < W; w++) sum += sim[k*W+w].margin;
      if (sum > high) high = sum, best = k;
    }
  }
  *answer = root->actions[best];
}
} // namespace flat

int main(int argc, char **argv) {
  using namespace flat;
  if (argc != 2) return 2;
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  CHECK(cublasSetStream(handle, cudaStreamPerThread));
  Optimizer opt(model_weights);
  std::mt19937 rng;
  sets::Actor actor(handle, opt, rng);
  unsigned seed;
  checkpoint::restore(argv[1], opt, alloc<Game>(B), rng, seed, false);
  assert(opt.step == 3000 * checkpoint::steps_per_update);
  auto root = alloc<Root>(1);
  auto sim = alloc<Game>(K*W);
  auto data = alloc<Sample>(M);
  auto ids = alloc<int>(K*W), next = alloc<int>(K*W), count = alloc<int>(1);
  auto answer = alloc<int>(1);
  // Header, 60 public locations, 60 public flags, 60 pile ordering slots.
  int x[185];
  while (fread(x, sizeof(x), 1, stdin) == 1) {
    Root host{};
    auto &g = host.g;
    g.round = x[0];
    g.steps = x[1];
    g.ptr = x[2];
    g.carry = x[3];
    assert(g.round >= 0 && g.round < 3 && g.steps >= 0 && g.steps < 400);
    assert(g.ptr >= 16 && g.ptr < 60 && x[4] >= 0 && x[4] < 3495);
    for (int id = 0; id < 60; id++) {
      int l = g.loc[id] = x[5+id];
      g.pub[id] = x[65+id];
      if (l == 3 || l == 4) {
        auto &col = g.cols[l-3][id/12];
        col.len++;
        if (id%12 < 3) col.wagers++;
        else {
          col.top = id%12-1;
          col.sum += col.top;
        }
      }
      int card = x[125+id];
      if (card >= 0) {
        assert(card < 60 && g.size[card/12] < 12);
        g.pile[card/12][g.size[card/12]++] = card;
      }
    }
    CHECK(cudaMemcpy(root, &host, sizeof(host), cudaMemcpyHostToDevice));
    complete<<<1,1>>>(root);
    encode<<<1,128>>>(root,nullptr,nullptr,data,actor.input[0]);
    actor.forward(1);
    rank_actions<<<1,1>>>(root,data,actor.output);
    bool search = 60-g.ptr <= FLAT_STOCK;
    if (search) {
      branch<false><<<dim3(1,W/32),32>>>(root,sim,ids,count,x[4]);
      while (true) {
        int n;
        CHECK(cudaMemcpy(&n,count,sizeof(int),cudaMemcpyDeviceToHost));
        if (!n) break;
        CHECK(cudaMemsetAsync(count,0,sizeof(int)));
        encode<<<n,128>>>(nullptr,sim,ids,data,actor.input[0]);
        actor.forward(n);
        rollout<<<n,32>>>(sim,ids,next,count,data,actor.output);
        std::swap(ids,next);
      }
      verify_end<<<dim3(1,K*W/128),128>>>(root,sim);
    }
    decision<<<1,1>>>(root,search ? sim : nullptr,answer);
    int a;
    CHECK(cudaMemcpy(&a,answer,sizeof(int),cudaMemcpyDeviceToHost));
    printf("%d %d\n",a,search ? W : 0);
    fflush(stdout);
  }
}
