// CUDA 13.0 CUPTI activity tracing for one warmed-up PPO update.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>

namespace {
FILE *trace;
void check(CUptiResult result) {
  if (result == CUPTI_SUCCESS)
    return;
  const char *msg = nullptr;
  cuptiGetResultString(result, &msg);
  fprintf(stderr, "CUPTI error %d: %s\n", result, msg);
  std::abort();
}

void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *limit) {
  *size = 8 << 20;
  *limit = 0;
  *buf = static_cast<uint8_t *>(std::malloc(*size));
  if (!*buf)
    std::abort();
}

void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t,
                       size_t valid) {
  CUpti_Activity *record = nullptr;
  while (valid) {
    auto result = cuptiActivityGetNextRecord(buf, valid, &record);
    if (result == CUPTI_ERROR_MAX_LIMIT_REACHED)
      break;
    check(result);
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      auto *k = reinterpret_cast<CUpti_ActivityKernel10 *>(record);
      fprintf(trace, "%lu\t%lu\t%d\t%d\t%d\t%s\n", k->start, k->end,
              k->gridX * k->gridY * k->gridZ, k->blockX * k->blockY * k->blockZ,
              k->registersPerThread, k->name);
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
      auto *m = reinterpret_cast<CUpti_ActivityMemcpy6 *>(record);
      fprintf(trace, "%lu\t%lu\t0\t0\t0\tcopy%d\n", m->start, m->end, m->copyKind);
    }
  }
  size_t dropped;
  check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
  if (dropped)
    std::abort();
  std::free(buf);
}
} // namespace

extern "C" void begin_trace() {
  trace = fopen("/out/activity.tsv", "w");
  if (!trace)
    std::abort();
  fprintf(trace, "start_ns\tend_ns\tblocks\tthreads\tregisters\tname\n");
  check(cuptiActivityRegisterCallbacks(request, complete));
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
}

extern "C" void end_trace() {
  check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
  check(cuptiActivityFlushAll(0));
  fclose(trace);
}
