// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// MD cluster-pair gather benchmark (GROMACS-style cluster-pair algorithm,
// Pall et al. 2020), fp32, port of the Spatz sp-mdgather benchmark.
// Runs both variants in one simulation, each timed and golden-checked:
//   1. vlxblk  (custom VLXBLK indexed 16-B block gather, raw pair list)
//   2. rvv     (plain-RVV vluxei32 element gather, expanded index array)
// See kernel/mdgather.c for the force model and the FLOP-count convention
// (17 FLOP per (i-atom, j-atom) pair).

#include <stdint.h>
#include <string.h>

#ifdef SPIKE
#include <stdio.h>
#else
#include "printf.h"
#endif

#include "runtime.h"
#include "kernel/mdgather.h"

extern uint64_t NC;
extern uint64_t LIST;
extern float CUT2;

extern float    coords[]       __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint16_t pairlist[]     __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern uint16_t pairlist_exp[] __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    forces[]       __attribute__((aligned(32 * NR_LANES), section(".l2")));
extern float    golden[]       __attribute__((aligned(32 * NR_LANES), section(".l2")));

// Golden check with a scaled (relative-ish) fp32 tolerance: forces
// accumulate LIST*4 terms (in a different order than the fp64 golden
// model), so allow 1% of the golden magnitude with an absolute floor of
// 1e-2.
static int md_check(const float *gold, const float *res, uint64_t n_atoms) {
  int errors = 0;
  for (uint64_t i = 0; i < n_atoms * 3; ++i) {
    const float exp = gold[i];
    const float got = res[i];
    float diff = exp - got;
    if (diff < 0)
      diff = -diff;
    float mag = (exp < 0) ? -exp : exp;
    const float tol = 0.01f * mag + 0.01f;
    if (diff > tol) {
      ++errors;
      if (errors < 8)
        printf("  mismatch at %lu: exp %x got %x\n", i,
               *(const uint32_t *)&gold[i], *(const uint32_t *)&res[i]);
    }
  }
  return errors;
}

static void clear_forces(void) {
  for (uint64_t i = 0; i < NC * 4 * 3; ++i)
    forces[i] = 0.0f;
}

typedef enum { VLXBLK, RVV } variant_e;

static const char *variant_name[] = {"vlxblk", "rvv"};

static int64_t run_variant(variant_e v) {
  clear_forces();

  start_timer();
  switch (v) {
    case VLXBLK:
      mdgather_vlxblk(forces, coords, pairlist, NC, LIST, CUT2);
      break;
    case RVV:
      mdgather_rvv(forces, coords, pairlist_exp, NC, LIST, CUT2);
      break;
  }
  stop_timer();

  return get_timer();
}

int main() {
  printf("\nMDGATHER: NC=%lu LIST=%lu (VLEN=%d, %d lanes)\n", NC, LIST, VLEN,
         NR_LANES);

  HW_CNT_READY;

  // 17 FLOP per (i-atom, j-atom) pair; see kernel/mdgather.c.
  // fp32 peak: 4 lanes x 2 fp32 FPU-ops x 2 (FMA) = 16 FLOP/cycle.
  const int64_t total_flops = (int64_t)NC * 4 * LIST * 4 * 17;

  int failed = 0;
  for (int v = 0; v < 2; ++v) {
    int64_t cycles = run_variant((variant_e)v);
    int errors = md_check(golden, forces, NC * 4);
    printf("[%s] cycles: %ld  %ld FLOP/1000cycles  %ld%% of fp32 peak (16 "
           "FLOP/cycle)  %s\n",
           variant_name[v], cycles, (long)(1000 * total_flops / cycles),
           (long)(100 * total_flops / (16 * cycles)),
           errors ? "FAILED" : "OK");
    if (errors)
      failed = 1;
  }

  return failed;
}
