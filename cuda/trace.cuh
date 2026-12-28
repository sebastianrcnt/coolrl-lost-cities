#pragma once
// Optional output fingerprints in launch order. Only included in TRACE=1
// builds.
#ifdef PPO_TRACE
#include <string>
namespace trace {
using Word = unsigned long long;

// Hash both offset and raw bits. Unsigned addition is independent of block
// order.
__global__ void fingerprint(const unsigned *words, int n, Word *dest) {
  Word sum = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    Word x = (Word(i) << 32) | words[i];
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    sum += x ^ (x >> 31);
  }
  for (int d = 16; d; d /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, d);
  if (threadIdx.x % 32 == 0)
    atomicAdd(dest, sum);
}

struct Trace {
  static constexpr int limit = 8192;
  Word *device = alloc<Word>(limit);
  std::vector<std::string> labels;
  std::vector<Word> host;
  void flush(FILE *out, int update, int epoch) {
    host.resize(labels.size());
    auto bytes = host.size() * sizeof(Word);
    CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemsetAsync(device, 0, bytes, cudaStreamPerThread));
    for (size_t i = 0; i < host.size(); i++)
      fprintf(out, "%d\t%d\t%s\t%016llx\n", update, epoch, labels[i].c_str(),
              host[i]);
    if (fflush(out) != 0) {
      perror("trace");
      exit(1);
    }
  }
};
inline Trace *active;
inline int index;
template <class T>
void record(const std::string &name, const T *data, int count) {
  int bytes = count * sizeof(T);
  if (bytes % 4 || active->labels.size() >= Trace::limit)
    abort();
  auto slot = active->device + active->labels.size();
  active->labels.push_back(std::to_string(index) + "\t" + name);
  int grid = blocks(bytes / 4);
  grid = grid < 512 ? grid : 512;
  fingerprint<<<grid, 256>>>(reinterpret_cast<const unsigned *>(data),
                             bytes / 4, slot);
}
} // namespace trace
#define TRACE_AT(i) (trace::index = (i))
#define TRACE_BUF(...) trace::record(__VA_ARGS__)
#else
#define TRACE_AT(i) ((void)0)
#define TRACE_BUF(...) ((void)0)
#endif
