// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VSXBLK (indexed block store) functional test on Ara. Scatters N_BLOCKS
// contiguous D-element blocks to a permutation of destination slots and
// verifies the result bit-exactly against a scalar golden. Distinct slots
// (an odd-multiplier permutation) make the result store-order-independent.

#include <stdint.h>
#include <string.h>

#ifdef SPIKE
#include <stdio.h>
#else
#include "printf.h"
#endif

#include "runtime.h"
#include "kernel/blkstore.h"

#define N_BLOCKS    256u
#define D           8u
#define DEST_BLOCKS 512u // more slots than blocks; scatter hits a subset

static float    src[N_BLOCKS * D]       __attribute__((aligned(32 * NR_LANES), section(".l2")));
static uint16_t idx[N_BLOCKS]           __attribute__((aligned(32 * NR_LANES), section(".l2")));
static float    dest[DEST_BLOCKS * D]   __attribute__((aligned(32 * NR_LANES), section(".l2")));
static float    golden[DEST_BLOCKS * D] __attribute__((aligned(32 * NR_LANES), section(".l2")));

int main() {
  // Permutation of slots: 251 is coprime with 512, so i*251+7 mod 512 is a
  // bijection -> the 256 blocks land in 256 distinct dest slots.
  for (unsigned i = 0; i < N_BLOCKS; ++i)
    idx[i] = (uint16_t)((i * 251u + 7u) % DEST_BLOCKS);

  for (unsigned i = 0; i < N_BLOCKS * D; ++i)
    src[i] = (float)(i + 1) * 0.5f;

  for (unsigned i = 0; i < DEST_BLOCKS * D; ++i) {
    dest[i]   = 0.0f; // sentinel: 0 == unwritten (src values are all nonzero)
    golden[i] = 0.0f;
  }

  // Scalar golden: the same scatter.
  for (unsigned b = 0; b < N_BLOCKS; ++b)
    for (unsigned d = 0; d < D; ++d)
      golden[(unsigned)idx[b] * D + d] = src[b * D + d];

  // Device under test.
  blkstore_vsxblk(dest, src, idx, N_BLOCKS, D);

  // Bit-exact check.
  const uint32_t *g = (const uint32_t *)golden;
  const uint32_t *r = (const uint32_t *)dest;
  int errors = 0;
  for (unsigned i = 0; i < DEST_BLOCKS * D; ++i)
    if (g[i] != r[i]) {
      if (errors < 8)
        printf("  mismatch at %u: exp %lx got %lx\n", i, (unsigned long)g[i],
               (unsigned long)r[i]);
      ++errors;
    }

  if (errors == 0)
    printf("blkstore vsxblk: PASSED (%u blocks, D=%u)\n", N_BLOCKS, D);
  else
    printf("blkstore vsxblk: FAILED (%d errors)\n", errors);

  return errors;
}
