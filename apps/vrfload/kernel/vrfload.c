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
#include "../../dictdecode/kernel/dictdecode.h"
#include <stddef.h>

void vrfload_vlxblk(const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  asm volatile("vsetblklen %0" ::"r"(d));

  size_t vlmax;
  asm volatile("vsetvli %0, zero, e32, m8, ta, ma" : "=r"(vlmax));

  // Flattened software-pipelined path (adopted 2026-08-25, uniform with
  // Spatz): two chunks per iteration, fixed index registers v2/v3, each
  // gather's index operand loaded two memory ops earlier -- the exposed
  // per-chunk index round trip (the Q4 residual wall) is covered by the
  // preceding gather. d >= 4 only: at d <= 2 the open blk_log2<=1 index
  // race forbids in-flight index loads (workaround path below). n_idx =
  // vlmax/d <= one e16 index register for every d >= 4, so the port
  // limitation is satisfied by construction. Last-body preloads read past
  // codes[] (harmless, values unused).
  unsigned int rem = n_codes * d;
  if (d >= 4) {
    const unsigned int nchunks = rem / (unsigned int)vlmax;
    if ((rem % (unsigned int)vlmax) == 0 && !(nchunks & 1) && nchunks >= 2) {
      const size_t n_idx = vlmax >> dsh;
      asm volatile("vsetvli zero, %[n], e16, m1, ta, ma\n"
                   "vle16.v v2, (%[c0])\n"
                   "vle16.v v3, (%[c1])\n"
                   :
                   : [n] "r"(n_idx), [c0] "r"(codes), [c1] "r"(codes + n_idx)
                   : "v2", "v3", "memory");
      const uint16_t *pl = codes + 2 * n_idx;
      unsigned int pairs = nchunks >> 1;
      while (pairs-- > 0) {
        asm volatile("vsetvli zero, %[g], e32, m8, ta, ma\n"
                     "vlxblkei16.v v8, (%[dict]), v2\n"
                     "vsetvli zero, %[n], e16, m1, ta, ma\n"
                     "vle16.v v2, (%[c0])\n"
                     "vsetvli zero, %[g], e32, m8, ta, ma\n"
                     "vlxblkei16.v v16, (%[dict]), v3\n"
                     "vsetvli zero, %[n], e16, m1, ta, ma\n"
                     "vle16.v v3, (%[c1])\n"
                     :
                     : [g] "r"(vlmax), [n] "r"(n_idx), [dict] "r"(dict),
                       [c0] "r"(pl), [c1] "r"(pl + n_idx)
                     : "v2", "v3", "v8", "v9", "v10", "v11", "v12", "v13",
                       "v14", "v15", "v16", "v17", "v18", "v19", "v20",
                       "v21", "v22", "v23", "memory");
        pl += 2 * n_idx;
      }
      return;
    }
  }
  unsigned int pong = 0;

  // Ara port limitation: the index-operand path streams at most ONE vector
  // register of indices per vlxblk (256 e16 at VLEN=4096). At d == 2 a
  // full-VLMAX chunk needs 512 indices, so cap the chunk at 512 elements.
  // d == 1: one index per ELEMENT, so one e16 index register covers only
  // vlmax/4 elements; d == 2: vlmax/2 (see below).
  const size_t chunk_max =
      (d == 1) ? (vlmax / 4) : (d == 2) ? (vlmax / 2) : vlmax;

  while (rem > 0) {
    const size_t gvl = (rem < chunk_max) ? rem : chunk_max;
    const size_t n_idx = gvl >> dsh;

    // Ping-pong index and data registers; both instructions are loads, so
    // consecutive chunks stream without RAW pairs. Index register LMUL:
    // n_idx = gvl/d exceeds the e16/m1 VLMAX (256 at VLEN=4096) for d == 2
    // (up to 512 indices) - use m2 there; a silent vsetvli clamp would
    // gather from stale index registers.
    if (d <= 2) {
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

// Packed-image scratch for the element-gather baseline: the full decoded
// stream (constant 64 KiB across the sweep). Lives in L2 like all app data.
static float rvv_pack_scratch[16384] __attribute__((aligned(256)));

void vrfload_rvv(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d) {
  // Layout-matched element-gather baseline (v2): SoA column gathers
  // (native vluxseg semantics; the verified v1 dictdecode kernel) plus a
  // memory transpose -- strided stores assemble the packed image in an L2
  // scratch, then unit-stride m8 loads materialize it in v8..v15, the same
  // VRF image vlxblk produces. In-register constructions were rejected on
  // measurement: Ara's lane-striped VRF lacks the spec's byte-ordered
  // cross-SEW register aliasing (a widening-pack expansion permutes
  // elements {0,2,4,6,1,3,5,7}), and vrgather-based index expansion is
  // catastrophically slow at m8 on Ara.
  dictdecode_rvv(rvv_pack_scratch, dict, codes, n_codes, d);

  unsigned int rem = n_codes * d;
  const float *sp = rvv_pack_scratch;
  while (rem > 0) {
    size_t gvl;
    asm volatile("vsetvli %[g], %[r], e32, m8, ta, ma"
                 : [g] "=r"(gvl)
                 : [r] "r"(rem));
    asm volatile("vle32.v v8, (%[s])\n"
                 :
                 : [s] "r"(sp)
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                   "memory");
    sp += gvl;
    rem -= gvl;
  }
}

// Bounce buffer for the sub-register packing path (max gvl = 2048 e32 at
// VLEN=8192). Lives in L2 like all app data, so the assembly round trip
// honestly pays the memory latency under study.
static uint32_t vle_pack_scratch[2048] __attribute__((aligned(256)));

void vrfload_vle(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  // Layout-matched vle baseline (v2): must leave records PACKED in v8..v15
  // exactly like vlxblk, not one record per register group. Above one
  // register the packing is free (register numbering); below it, the packed
  // image is assembled in a scratch buffer with unit-stride per-record
  // stores and materialized by one m8 load. (vslideup placement serializes
  // on the destination group and is strictly slower; RVV has no in-register
  // interleave that avoids either cost.)
  size_t epr; // e32 elements per single register (VLMAX at m1)
  asm volatile("vsetvli %0, zero, e32, m1, ta, ma" : "=r"(epr));

  if (d >= epr) {
    const unsigned int r = (unsigned int)(d / epr); // registers per record
    unsigned int i = 0;
    if (r == 1) {
      asm volatile("vsetvli zero, %0, e32, m1, ta, ma" ::"r"(d));
      for (; i + 8 <= n_codes; i += 8) {
        const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
        const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
        const float *s2 = dict + ((size_t)codes[i + 2] << dsh);
        const float *s3 = dict + ((size_t)codes[i + 3] << dsh);
        asm volatile("vle32.v v8, (%[s0])\n"
                     "vle32.v v9, (%[s1])\n"
                     "vle32.v v10, (%[s2])\n"
                     "vle32.v v11, (%[s3])\n"
                     :
                     : [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [s3] "r"(s3)
                     : "v8", "v9", "v10", "v11", "memory");
        const float *s4 = dict + ((size_t)codes[i + 4] << dsh);
        const float *s5 = dict + ((size_t)codes[i + 5] << dsh);
        const float *s6 = dict + ((size_t)codes[i + 6] << dsh);
        const float *s7 = dict + ((size_t)codes[i + 7] << dsh);
        asm volatile("vle32.v v12, (%[s4])\n"
                     "vle32.v v13, (%[s5])\n"
                     "vle32.v v14, (%[s6])\n"
                     "vle32.v v15, (%[s7])\n"
                     :
                     : [s4] "r"(s4), [s5] "r"(s5), [s6] "r"(s6), [s7] "r"(s7)
                     : "v12", "v13", "v14", "v15", "memory");
      }
      for (; i < n_codes; ++i) {
        const float *s0 = dict + ((size_t)codes[i] << dsh);
        asm volatile("vle32.v v8, (%[s])\n" ::[s] "r"(s0) : "v8", "memory");
      }
    } else if (r == 2) {
      asm volatile("vsetvli zero, %0, e32, m2, ta, ma" ::"r"(d));
      for (; i + 4 <= n_codes; i += 4) {
        const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
        const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
        const float *s2 = dict + ((size_t)codes[i + 2] << dsh);
        const float *s3 = dict + ((size_t)codes[i + 3] << dsh);
        asm volatile("vle32.v v8, (%[s0])\n"
                     "vle32.v v10, (%[s1])\n"
                     "vle32.v v12, (%[s2])\n"
                     "vle32.v v14, (%[s3])\n"
                     :
                     : [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [s3] "r"(s3)
                     : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                       "memory");
      }
      for (; i < n_codes; ++i) {
        const float *s0 = dict + ((size_t)codes[i] << dsh);
        asm volatile("vle32.v v8, (%[s])\n" ::[s] "r"(s0)
                     : "v8", "v9", "memory");
      }
    } else if (r == 4) {
      asm volatile("vsetvli zero, %0, e32, m4, ta, ma" ::"r"(d));
      for (; i + 2 <= n_codes; i += 2) {
        const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
        const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
        asm volatile("vle32.v v8, (%[s0])\n"
                     "vle32.v v12, (%[s1])\n"
                     :
                     : [s0] "r"(s0), [s1] "r"(s1)
                     : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                       "memory");
      }
      for (; i < n_codes; ++i) {
        const float *s0 = dict + ((size_t)codes[i] << dsh);
        asm volatile("vle32.v v8, (%[s])\n" ::[s] "r"(s0)
                     : "v8", "v9", "v10", "v11", "memory");
      }
    } else {
      asm volatile("vsetvli zero, %0, e32, m8, ta, ma" ::"r"(d));
      for (; i < n_codes; ++i) {
        const float *s0 = dict + ((size_t)codes[i] << dsh);
        asm volatile("vle32.v v8, (%[s])\n" ::[s] "r"(s0)
                     : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                       "memory");
      }
    }
    return;
  }

  size_t vlmax8;
  asm volatile("vsetvli %0, zero, e32, m8, ta, ma" : "=r"(vlmax8));
  float *const scr = (float *)vle_pack_scratch;
  unsigned int rem = n_codes << dsh;
  while (rem > 0) {
    const size_t gvl = rem < vlmax8 ? rem : vlmax8;
    const size_t n_rec = gvl >> dsh;
    asm volatile("vsetvli zero, %0, e32, m1, ta, ma" ::"r"(d));
    float *sp = scr;
    size_t i = 0;
    for (; i + 2 <= n_rec; i += 2) {
      const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
      const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
      asm volatile("vle32.v v1, (%[s0])\n"
                   "vle32.v v2, (%[s1])\n"
                   "vse32.v v1, (%[o0])\n"
                   "vse32.v v2, (%[o1])\n"
                   :
                   : [s0] "r"(s0), [s1] "r"(s1), [o0] "r"(sp), [o1] "r"(sp + d)
                   : "v1", "v2", "memory");
      sp += 2 * (size_t)d;
    }
    for (; i < n_rec; ++i) {
      const float *s0 = dict + ((size_t)codes[i] << dsh);
      asm volatile("vle32.v v1, (%[s])\n"
                   "vse32.v v1, (%[o])\n"
                   :
                   : [s] "r"(s0), [o] "r"(sp)
                   : "v1", "memory");
      sp += d;
    }
    asm volatile("vsetvli zero, %[g], e32, m8, ta, ma\n"
                 "vle32.v v8, (%[sc])\n"
                 :
                 : [g] "r"(gvl), [sc] "r"(scr)
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                   "memory");
    codes += n_rec;
    rem -= gvl;
  }
}
