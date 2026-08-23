// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// Load-only variants of the dictdecode kernels: materialize indexed blocks
// in the VRF and never store them back. Models fused consumers (VQ-LLM
// inference dequantization) where decompressed data feeds the FPUs
// straight from the VRF. Loaded groups are overwritten by later loads;
// correctness of the identical load path is established by the caller's
// untimed load+store check stage (the dictdecode kernels).
//
// Runtime slot width D (power of two): vlxblk supports 2 <= D <= 1024
// (D == 1 is by definition vluxei); rvv and vle support 1 <= D <= 1024.

#include "vrfload.h"
#include <stddef.h>

void vrfload_vlxblk(const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  asm volatile("vsetblklen %0" ::"r"(d));

  size_t vlmax;
  asm volatile("vsetvli %0, zero, e32, m8, ta, ma" : "=r"(vlmax));

  unsigned int rem = n_codes * d;
  unsigned int pong = 0;

  // Ara port limitation: the index-operand path streams at most ONE vector
  // register of indices per vlxblk (256 e16 at VLEN=4096). At d == 2 a
  // full-VLMAX chunk needs 512 indices, so cap the chunk at 512 elements.
  const size_t chunk_max = (d == 2) ? (vlmax / 2) : vlmax;

  while (rem > 0) {
    const size_t gvl = (rem < chunk_max) ? rem : chunk_max;
    const size_t n_idx = gvl >> dsh;

    // Ping-pong index and data registers; both instructions are loads, so
    // consecutive chunks stream without RAW pairs. Index register LMUL:
    // n_idx = gvl/d exceeds the e16/m1 VLMAX (256 at VLEN=4096) for d == 2
    // (up to 512 indices) - use m2 there; a silent vsetvli clamp would
    // gather from stale index registers.
    if (d == 2) {
      // KNOWN-OPEN (deferred): at blk_log2 = 1 the second of two
      // back-to-back vlxblk chunks gathers its first blocks with index 0
      // before the index stream arrives (RTL race in the port's index
      // operand path; register scheduling does not close it - see the
      // DEBUG note). Chunks are capped at one index register and NOT
      // ping-ponged; the d2 point remains golden-FAILING (7 elements)
      // and is reported as an estimate.
      asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                   "vle16.v v2, (%[codes])\n"
                   "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                   "vlxblkei16.v v8, (%[dict]), v2\n"
                   :
                   : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                     [dict] "r"(dict)
                   : "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                     "v15", "memory");
    } else {
      if (pong)
        asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                     "vle16.v v3, (%[codes])\n"
                     "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                     "vlxblkei16.v v16, (%[dict]), v3\n"
                     :
                     : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                       [dict] "r"(dict)
                     : "v3", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                       "v23", "memory");
      else
        asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                     "vle16.v v2, (%[codes])\n"
                     "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                     "vlxblkei16.v v8, (%[dict]), v2\n"
                     :
                     : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                       [dict] "r"(dict)
                     : "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                       "v15", "memory");
    }

    pong ^= 1;
    codes += n_idx;
    rem -= gvl;
  }
}

void vrfload_rvv(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d) {
  const unsigned int stride_b = d * sizeof(float);
  const unsigned int sh = __builtin_ctz(stride_b);

  while (n_codes > 0) {
    size_t c;
    asm volatile("vsetvli %[c], %[n], e32, m8, ta, ma"
                 : [c] "=r"(c)
                 : [n] "r"(n_codes));

    // 32-bit byte offsets once per chunk: offs[i] = code[i] << sh.
    asm volatile("vsetvli zero, %[c], e16, m4, ta, ma\n"
                 "vle16.v v4, (%[codes])\n"
                 "vwaddu.vx v8, v4, zero\n"
                 "vsetvli zero, %[c], e32, m8, ta, ma\n"
                 "vsll.vx v8, v8, %[sh]\n"
                 :
                 : [c] "r"(c), [codes] "r"(codes), [sh] "r"(sh)
                 : "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
                   "v13", "v14", "v15", "memory");

    if (d == 1) {
      asm volatile("vluxei32.v v16, (%[d0]), v8\n"
                   :
                   : [d0] "r"(dict)
                   : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                     "memory");
    } else {
      const float *dcol = dict;
      for (unsigned int f = 0; f < d; f += 2) {
        asm volatile("vluxei32.v v16, (%[d0]), v8\n"
                     "vluxei32.v v24, (%[d1]), v8\n"
                     :
                     : [d0] "r"(dcol), [d1] "r"(dcol + 1)
                     : "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                       "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                       "v30", "v31", "memory");
        dcol += 2;
      }
    }

    codes += c;
    n_codes -= c;
  }
}

void vrfload_vle(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  // LMUL from the RUNTIME register capacity, not a hardcoded VLEN: a
  // threshold assuming VLEN=4096 silently clamps vl on smaller-VLEN
  // configs and half the block never loads (the recurring vsetvli-clamp
  // bug class; bit-exact failures start exactly at element VLEN/32).
  unsigned int epr; // e32 elements per single register (VLMAX at m1)
  asm volatile("vsetvli %0, zero, e32, m1, ta, ma" : "=r"(epr));
  if (d <= epr)
    asm volatile("vsetvli zero, %0, e32, m1, ta, ma" ::"r"(d));
  else if (d <= 2 * epr)
    asm volatile("vsetvli zero, %0, e32, m2, ta, ma" ::"r"(d));
  else if (d <= 4 * epr)
    asm volatile("vsetvli zero, %0, e32, m4, ta, ma" ::"r"(d));
  else
    asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(d));

  unsigned int i = 0;
  // x4 unroll over distinct single registers (m1 only; larger slots use
  // the m8-aligned rotating loop below).
  for (; d <= epr && i + 4 <= n_codes; i += 4) {
    const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
    const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
    const float *s2 = dict + ((size_t)codes[i + 2] << dsh);
    const float *s3 = dict + ((size_t)codes[i + 3] << dsh);
    asm volatile("vle32.v v1, (%[s0])\n"
                 "vle32.v v2, (%[s1])\n"
                 "vle32.v v3, (%[s2])\n"
                 "vle32.v v4, (%[s3])\n"
                 :
                 : [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [s3] "r"(s3)
                 : "v1", "v2", "v3", "v4", "memory");
  }

  for (; i + 2 <= n_codes; i += 2) {
    const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
    const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
    asm volatile("vle32.v v8, (%[s0])\n"
                 "vle32.v v16, (%[s1])\n"
                 :
                 : [s0] "r"(s0), [s1] "r"(s1)
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                   "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                   "memory");
  }

  for (; i < n_codes; ++i) {
    const float *s = dict + ((size_t)codes[i] << dsh);
    asm volatile("vle32.v v8, (%[s])\n"
                 :
                 : [s] "r"(s)
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                   "memory");
  }
}
