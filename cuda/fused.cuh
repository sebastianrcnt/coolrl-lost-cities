#pragma once
#include <cublasLt.h>

// Reuse a fixed matmul algorithm and workspace for every call at this shape.
// The epilogue folds bias and ReLU into the BF16 output store.
struct Fused {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, d;
  cublasLtMatmulAlgo_t algo;
  static constexpr size_t workspace_size = 8 << 20;
  template <typename T> void set(cublasLtMatmulDescAttributes_t attr, T val) {
    CHECK(cublasLtMatmulDescSetAttribute(op, attr, &val, sizeof(val)));
  }
  void init(cublasLtHandle_t lt, int rows, int k, int stride, BF *bias, int out = H) {
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    set(CUBLASLT_MATMUL_DESC_EPILOGUE, bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU);
    if (bias) set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias);
    CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, out, k, out));
    CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, rows, stride));
    CHECK(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, out, rows, out));
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
        sizeof(workspace_size)));
    cublasLtMatmulHeuristicResult_t candidate{};
    int n;
    CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, d, d, pref, 1,
                                         &candidate, &n));
    if (!n) {
      fprintf(stderr, "No fused kernel rows=%d k=%d\n", rows, k);
      exit(1);
    }
    algo = candidate.algo;
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
  }
  void run(cublasLtHandle_t lt, void *work, BF *w, BF *x, BF *y,
           cudaStream_t stream = cudaStreamPerThread) {
    float one = 1, zero = 0;
    CHECK(cublasLtMatmul(lt, op, &one, w, a, x, b, &zero, y, d, y, d, &algo,
                         work, workspace_size, stream));
  }
  ~Fused() {
    cublasLtMatmulDescDestroy(op);
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(d);
  }
};
