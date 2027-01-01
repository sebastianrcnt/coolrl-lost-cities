// Replay scripts/past/fifth_rollout.py traces with the trainer's game and legality kernels.
#include "game.cuh"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int N = 4096, Rows = N * 3, Max = 1200;
struct Meta {
  int deck[3][60], coin[3], seat, round, left, action, prefix;
};
struct Outcome {
  int own, rival, opened, steps, margin;
};
static_assert(sizeof(Meta) == 188 * 4 && sizeof(Outcome) == 5 * 4);

__device__ int opened(const Game &g, int seat) {
  int count = 0;
  for (int c = 0; c < 5; c++)
    count += g.cols[seat][c].len > 0;
  return count;
}

__device__ int points(const Game &g, int seat) {
  int sum = 0;
  for (int c = 0; c < 5; c++)
    sum += g.cols[seat][c].score();
  return sum;
}

__global__ void replay(const Meta *meta, const unsigned char *prefix,
                       const unsigned char *trace, int length,
                       const Outcome *expected, int *errors) {
  const int row = blockIdx.x, arm = row / N, i = row % N;
  const Meta &m = meta[i];
  const Outcome &ref = expected[row];
  if (m.prefix < 0 || m.prefix >= Max || m.round < 0 || m.round >= 3 ||
      m.seat < 0 || m.seat > 1) {
    if (!threadIdx.x)
      errors[row] = 7;
    return;
  }
  __shared__ Game g;
  __shared__ unsigned char mask[96];
  __shared__ int status;
  if (!threadIdx.x) {
    status = 0;
    g.round = g.carry = 0;
    g.deal(m.deck[0], m.coin[0]);
  }
  __syncwarp();
  for (int t = -m.prefix; t < length; t++) {
    g.legal(mask);
    __syncwarp();
    if (!threadIdx.x) {
      int a = t < 0 ? prefix[i * Max + t + m.prefix] : trace[row * length + t];
      if (a >= 96 || !mask[a]) {
        status = 1;
      } else if (!t && (g.turn != m.seat || g.round != m.round ||
                        60 - g.ptr != m.left || opened(g, m.seat) != 4 ||
                        (arm == 0 && a != m.action))) {
        status = 2;
      } else {
        bool done = g.play(a);
        if (!t && opened(g, m.seat) != (arm == 0 ? 5 : 4))
          status = 3;
        if (done && !status) {
          if (g.round == m.round &&
              (t < 0 || g.steps != ref.steps || opened(g, m.seat) != ref.opened ||
               points(g, m.seat) != ref.own || points(g, 1 - m.seat) != ref.rival))
            status = 4;
          g.carry += g.margin;
          if (!status && ++g.round == 3)
            status = ((1 - 2 * m.seat) * g.carry == ref.margin) ? -1 : 5;
          if (!status)
            g.deal(m.deck[g.round], m.coin[g.round]);
        }
      }
    }
    __syncwarp();
    if (status)
      break;
    __syncwarp();
  }
  if (!threadIdx.x)
    errors[row] = status ? status : 6;
}

void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}

template <class T> T *buffer(size_t n) {
  T *p;
  check(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

template <class T> void upload(std::istream &file, T *dst, size_t n) {
  std::vector<T> h(n);
  if (!file.read(reinterpret_cast<char *>(h.data()), n * sizeof(T)))
    throw std::runtime_error("truncated trace");
  check(cudaMemcpy(dst, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  const std::string dir = std::string(argv[1]) + "/";
  Meta *m = buffer<Meta>(N);
  Outcome *o = buffer<Outcome>(Rows);
  auto *p = buffer<unsigned char>(N * Max);
  auto *a = buffer<unsigned char>(Rows * Max);
  int *errors = buffer<int>(Rows);
  std::ifstream meta(dir + "meta.bin", std::ios::binary);
  std::ifstream prefix(dir + "prefix.bin", std::ios::binary);
  upload(meta, m, N);
  upload(prefix, p, N * Max);
  std::vector<int> h(Rows);
  for (int i = 0; i < 64; i++) {
    std::ifstream file(dir + "trace" + std::to_string(i) + ".bin", std::ios::binary);
    int length;
    if (!file.read(reinterpret_cast<char *>(&length), 4) || length < 1 || length > Max)
      return 3;
    upload(file, o, Rows);
    upload(file, a, Rows * length);
    replay<<<Rows, 32>>>(m, p, a, length, o, errors);
    check(cudaGetLastError());
    check(cudaMemcpy(h.data(), errors, Rows * sizeof(int), cudaMemcpyDeviceToHost));
    for (int j = 0; j < Rows; j++)
      if (h[j] != -1) {
        printf("repeat %d row %d error %d\n", i, j, h[j]);
        return 1;
      }
  }
  printf("%d games verified\n", Rows * 64);
}
