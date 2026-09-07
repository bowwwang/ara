// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VSXBLK indexed block store kernel. The store counterpart of the VLXBLK
// gather in dictdecode: instead of gathering dict[idx] into a register and
// storing it out unit-stride, this loads the source data unit-stride into a
// register and SCATTERS it as blocks to dest[idx]. Chunking mirrors the
// load: each chunk's vl is a multiple of the block length, and one e16
// index register (<= 256 indices at VLEN=4096) covers the chunk.

#include "blkstore.h"

void blkstore_vsxblk(float *dest, const float *src, const uint16_t *idx,
                     unsigned int n_blocks, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  // Block length in elements (power of two). Hoisted out of the chunk loop.
  asm volatile("vsetblklen %0" ::"r"(d));

  size_t vlmax;
  asm volatile("vsetvli %0, zero, e32, m8, ta, ma" : "=r"(vlmax));

  // Cap the chunk so its index count fits one e16 register (256 at
  // VLEN=4096): d==1 -> vlmax/4 elements, d==2 -> vlmax/2, else vlmax.
  const size_t chunk_max =
      (d == 1) ? (vlmax / 4) : (d == 2) ? (vlmax / 2) : vlmax;

  unsigned int rem = n_blocks * d; // total elements to store
  const float *sp = src;           // source advances (source-sequential)
  const uint16_t *ip = idx;         // indices advance
  // dest base stays fixed; the (absolute) block indices select the slot.

  while (rem > 0) {
    const size_t gvl = (rem < chunk_max) ? rem : chunk_max;
    const size_t n_idx = gvl >> dsh;

    asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                 "vle16.v v2, (%[idx])\n"
                 "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                 "vle32.v v8, (%[src])\n"
                 "vsxblkei16.v v8, (%[dest]), v2\n"
                 :
                 : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [idx] "r"(ip),
                   [src] "r"(sp), [dest] "r"(dest)
                 : "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                   "v15", "memory");

    sp += gvl;
    ip += n_idx;
    rem -= gvl;
  }
}
