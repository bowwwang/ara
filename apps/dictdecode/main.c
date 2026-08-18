// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// Dictionary decompression benchmark (database dictionary decoding /
// large-block gather study), port of the Spatz sp-dictdecode benchmark
// with a RUNTIME slot width D:
//   out[i*D .. i*D+D-1] = dict[code[i]*D .. code[i]*D+D-1]
// Zero FLOPs - throughput (bytes out per cycle) is the metric. Runs three
// variants in one simulation, each timed and verified bit-exactly:
//   1. vlxblk   (custom VLXBLK indexed block gather)
//   2. rvv      (plain-RVV vluxei32 element gather, column-decomposed)
//   3. vle-loop (scalar loop of unit-stride vle32/vse32 D-element copies)

#include <stdint.h>
#include <string.h>

#ifdef SPIKE
#include <stdio.h>
#else
#include "printf.h"
#endif

#include "runtime.h"
#include "kernel/dictdecode.h"

extern uint64_t N_CODES;
extern uint64_t K;
extern uint64_t D;

extern float    dict[]       __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint16_t codes[]      __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    out[]        __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    golden_out[] __attribute__((aligned(32 * NR_LANES), section(".l2")));

// Pure copy benchmark: verify with an exact bit match.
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

// The dictionary holds Gaussian values (never exactly 0.0f), so a zero
// fill is a safe reset that exposes missing writes.
static void clear_out(void) {
  for (uint64_t i = 0; i < N_CODES * D; ++i)
    out[i] = 0.0f;
}

typedef enum { VLXBLK, RVV, VLE_LOOP } variant_e;

static const char *variant_name[] = {"vlxblk", "rvv", "vle-loop"};

static int64_t run_variant(variant_e v) {
  clear_out();

  start_timer();
  switch (v) {
    case VLXBLK:
      dictdecode_vlxblk(out, dict, codes, N_CODES, D);
      break;
    case RVV:
      dictdecode_rvv(out, dict, codes, N_CODES, D);
      break;
    case VLE_LOOP:
      dictdecode_vle(out, dict, codes, N_CODES, D);
      break;
  }
  stop_timer();

  return get_timer();
}

int main() {
  printf("\nDICTDECODE: N_CODES=%lu K=%lu D=%lu (%lu-B blocks, VLEN=%d, %d "
         "lanes)\n",
         N_CODES, K, D, D * sizeof(float), VLEN, NR_LANES);

  HW_CNT_READY;

  // Throughput metric: decoded output bytes per cycle, against the 16
  // B/cycle peak of Ara's 128-bit AXI port.
  const int64_t bytes_out = (int64_t)N_CODES * D * sizeof(float);

  int failed = 0;
  for (int v = 0; v < 3; ++v) {
    int64_t cycles = run_variant((variant_e)v);
    int errors = dict_check(golden_out, out, N_CODES * D);
    printf("[%s] cycles: %ld  %ld bytes_out/1000cycles  %ld%% of 16 B/cycle "
           "AXI peak  %s\n",
           variant_name[v], cycles, (long)(1000 * bytes_out / cycles),
           (long)(100 * bytes_out / (16 * cycles)),
           errors ? "FAILED" : "OK");
    if (errors)
      failed = 1;
  }

  return failed;
}
