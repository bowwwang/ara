// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VRF materialization benchmark (Ara port of the Spatz sp-vrfload
// sensitivity test): the load stage of indexed block decode in isolation.
// The TIMED region loads every referenced block into the VRF and never
// stores it back - modeling fused consumers (VQ-LLM dequantization). The
// UNTIMED check stage re-runs the identical load path through the
// dictdecode load+store kernels and compares bit-exactly against golden.
// Three variants per run: vlxblk (skipped at D==1, where it is by
// definition vluxei), rvv element gather, scalar-driven vle loop.

#include <stdint.h>
#include <string.h>

#ifdef SPIKE
#include <stdio.h>
#else
#include "printf.h"
#endif

#include "runtime.h"
#include "kernel/vrfload.h"
#include "../dictdecode/kernel/dictdecode.h"

extern uint64_t N_CODES;
extern uint64_t K;
extern uint64_t D;

extern float    dict[]       __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint16_t codes[]      __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    out[]        __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    golden_out[] __attribute__((aligned(32 * NR_LANES), section(".l2")));

static int dict_check(const float *gold, const float *res, uint64_t n) {
  const uint32_t *g = (const uint32_t *)gold;
  const uint32_t *r = (const uint32_t *)res;
  int errors = 0;
  for (uint64_t i = 0; i < n; ++i) {
    if (g[i] != r[i]) {
      ++errors;
      if (errors < 8)
        printf("  mismatch at %lu: exp %x got %x\n", i, g[i], r[i]);
    }
  }
  return errors;
}

static void clear_out(void) {
  for (uint64_t i = 0; i < N_CODES * D; ++i)
    out[i] = 0.0f;
}

typedef enum { VLXBLK, RVV, VLE_LOOP } variant_e;
static const char *variant_name[] = {"vlxblk", "rvv", "vle-loop"};

int main() {
  printf("\nVRFLOAD: N_CODES=%lu K=%lu D=%lu (%lu-B blocks, VLEN=%d, %d lanes)"
         "\n", N_CODES, K, D, D * sizeof(float), VLEN, NR_LANES);

  HW_CNT_READY;

  const int64_t bytes_in = (int64_t)N_CODES * D * sizeof(float);

  int failed = 0;
  for (int v = 0; v < 3; ++v) {
    if (0 && v == VLXBLK && D == 1) { // d1 ENABLED (task-2, 2026-08-25):
      // semantically = vluxei, but vlxblk consumes raw codes natively while
      // vluxei needs the byte-offset translation (widen+shift, 2x index
      // bytes) -- the costs differ and must be measured, not assumed.
      printf("[vlxblk] skipped at D=1 (identical to vluxei by definition)\n");
      continue;
    }

    // TIMED: load-only.
    start_timer();
    switch ((variant_e)v) {
      case VLXBLK:   vrfload_vlxblk(dict, codes, N_CODES, D); break;
      case RVV:      vrfload_rvv(dict, codes, N_CODES, D); break;
      case VLE_LOOP: vrfload_vle(dict, codes, N_CODES, D); break;
    }
    stop_timer();
    int64_t cycles = get_timer();

    // UNTIMED check: identical load path plus store-back, bit-exact.
    clear_out();
    switch ((variant_e)v) {
      case VLXBLK:   dictdecode_vlxblk(out, dict, codes, N_CODES, D); break;
      case RVV:      dictdecode_rvv(out, dict, codes, N_CODES, D); break;
      case VLE_LOOP: dictdecode_vle(out, dict, codes, N_CODES, D); break;
    }
    int errors = dict_check(golden_out, out, N_CODES * D);

    printf("[%s] cycles: %ld  %ld bytes_in/1000cycles  %ld%% of 16 B/cycle "
           "AXI load peak  %s\n",
           variant_name[v], cycles, (long)(1000 * bytes_in / cycles),
           (long)(100 * bytes_in / (16 * cycles)),
           errors ? "CHECK-FAILED" : "CHECK-OK");
    if (errors)
      failed = 1;
  }

  return failed;
}
