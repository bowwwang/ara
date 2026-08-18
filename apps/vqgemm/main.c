// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VQ-GEMM benchmark: C[M][N] = A[M][K] @ dequant(B[K][N]) where B is
// vector-quantized with two additive codebooks (CB_N entries of D fp16
// elements each), uint8 indices and one fp16 scale per B row.
// Runs four variants in one simulation, each timed separately:
//   1. rvv-fused          (baseline: vle16 per codebook entry, no B tile)
//   2. vlxblk-fused       (vlxblkei8.v block gather, no B tile)
//   3. rvv-materialized   (dequant to b_work, then dense GEMM)
//   4. vlxblk-materialized

#include <stdint.h>
#include <string.h>

#ifdef SPIKE
#include <stdio.h>
#else
#include "printf.h"
#endif

#include "runtime.h"
#include "kernel/vqgemm.h"

extern uint64_t M;
extern uint64_t N;
extern uint64_t K;
extern uint64_t D;
extern uint64_t CB_N;

extern f16     a[]        __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     cb0[]      __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     cb1[]      __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint8_t idx0[]     __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint8_t idx1[]     __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     scales[]   __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     c[]        __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     b_work[]   __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern f16     g[]        __attribute__((aligned(32 * NR_LANES), section(".l2")));

static int fp16_check(const f16 *gold, const f16 *res, uint64_t m,
                      uint64_t n) {
  int errors = 0;
  for (uint64_t i = 0; i < m * n; ++i) {
    float diff = (float)gold[i] - (float)res[i];
    if (diff < 0)
      diff = -diff;
    if (diff > 0.15f) {
      ++errors;
      if (errors < 8)
        printf("  mismatch at %lu: exp %x got %x\n", i,
               *(const uint16_t *)&gold[i], *(const uint16_t *)&res[i]);
    }
  }
  return errors;
}

static void clear_c(void) {
  for (uint64_t i = 0; i < M * N; ++i)
    c[i] = (f16)0.0f;
}

typedef enum {
  RVV_FUSED,
  VLXBLK_FUSED,
  RVV_MAT,
  VLXBLK_MAT
} variant_e;

static const char *variant_name[] = {"rvv-fused", "vlxblk-fused",
                                     "rvv-materialized",
                                     "vlxblk-materialized"};

static int64_t run_variant(variant_e v) {
  clear_c();

  start_timer();
  switch (v) {
    case RVV_FUSED:
      for (uint64_t m = 0; m < M; ++m)
        vq_gemv_rvv(c + m * N, a + m * K, cb0, cb1, idx0, idx1, scales, K, N,
                    D);
      break;
    case VLXBLK_FUSED:
      for (uint64_t m = 0; m < M; ++m)
        vq_gemv_vlxblk(c + m * N, a + m * K, cb0, cb1, idx0, idx1, scales, K,
                       N, D);
      break;
    case RVV_MAT:
      vq_dequant_rvv(b_work, cb0, cb1, idx0, idx1, scales, K, N, D);
      for (uint64_t m = 0; m < M; ++m)
        dense_gemv_f16(c + m * N, a + m * K, b_work, K, N);
      break;
    case VLXBLK_MAT:
      vq_dequant_vlxblk(b_work, cb0, cb1, idx0, idx1, scales, K, N, D);
      for (uint64_t m = 0; m < M; ++m)
        dense_gemv_f16(c + m * N, a + m * K, b_work, K, N);
      break;
  }
  stop_timer();

  return get_timer();
}

int main() {
  printf("\nVQ-GEMM: M=%lu N=%lu K=%lu D=%lu CB_N=%lu (VLEN=%d, %d lanes)\n",
         M, N, K, D, CB_N, VLEN, NR_LANES);

  HW_CNT_READY;

  int failed = 0;
  for (int v = 0; v < 4; ++v) {
    int64_t cycles = run_variant((variant_e)v);
    int errors = fp16_check(g, c, M, N);
    printf("[%s] cycles: %ld  %s\n", variant_name[v], cycles,
           errors ? "FAILED" : "OK");
    if (errors)
      failed = 1;
  }

  return failed;
}
