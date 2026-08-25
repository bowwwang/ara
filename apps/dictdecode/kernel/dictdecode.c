// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// Database dictionary decompression, port of the Spatz sp-dictdecode
// benchmark to Ara with a RUNTIME slot width D (power of two, >= 4):
//   out[i*D .. i*D+D-1] = dict[code[i]*D .. code[i]*D+D-1]
//
// Pure indexed-block-copy engine test (structurally VQ decode without
// arithmetic). Three variants:
//   - dictdecode_vlxblk: custom VLXBLK indexed block loads (one index per
//     D*4-byte block, blocks fetched destination-contiguous).
//   - dictdecode_rvv: plain-RVV element-gather baseline, column-decomposed
//     like the Spatz sp-dictdecode baseline: the per-code byte offset
//     (code * D*4) is built once per chunk (vle16 + vwaddu widen + vsll),
//     then reused by D vluxei32 gathers (one per slot lane, the base
//     pointer absorbs the +4*f lane offset) whose results are written back
//     with D strided stores (stride = D*4 bytes).
//   - dictdecode_vle: scalar-driven loop, one unit-stride vle32/vse32 pair
//     of D elements per code (the canonical large-block alternative). The
//     vsetvli is hoisted (D is loop-invariant) and the loop is unrolled 4x
//     over distinct vector registers to minimize scalar overhead and let
//     the loads/stores of independent codes overlap.

#include "dictdecode.h"
#include <stddef.h>

void dictdecode_vlxblk(float *out, const float *dict, const uint16_t *codes,
                       unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d);

  // Block length in elements (power of two). Hoisted out of the chunk loop.
  asm volatile("vsetblklen %0" ::"r"(d));

  size_t vlmax;
  asm volatile("vsetvli %0, zero, e32, m8, ta, ma" : "=r"(vlmax));

  // Total element count. Chunks are clamped to VLMAX explicitly, so every
  // chunk's vl is a multiple of d (VLMAX = 1024 at e32/m8 for VLEN=4096,
  // and the remainder is n_codes*d minus multiples of VLMAX), satisfying
  // the VLXBLK "vl multiple of blk_len" constraint.
  // n_idx = vl/d <= VLMAX/4 = 256 uint16 indices fit e16/m1 (VLEN=4096).
  unsigned int rem = n_codes * d;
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

    // Ping-pong both the index register and the m8 data group so the next
    // chunk's index load / gather does not stall on WAR hazards against
    // the previous chunk's still-draining gather / store. Index register
    // LMUL: n_idx exceeds the e16/m1 VLMAX for d == 2 - use m2 there.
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
                   "vse32.v v8, (%[out])\n"
                     :
                   : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                     [dict] "r"(dict), [out] "r"(out)
                   : "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                     "v15", "memory");
    } else {
      if (pong)
        asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                     "vle16.v v3, (%[codes])\n"
                     "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                     "vlxblkei16.v v16, (%[dict]), v3\n"
                     "vse32.v v16, (%[out])\n"
                     :
                     : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                       [dict] "r"(dict), [out] "r"(out)
                     : "v3", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                       "v23", "memory");
      else
        asm volatile("vsetvli zero, %[n_idx], e16, m1, ta, ma\n"
                     "vle16.v v2, (%[codes])\n"
                     "vsetvli zero, %[gvl], e32, m8, ta, ma\n"
                     "vlxblkei16.v v8, (%[dict]), v2\n"
                     "vse32.v v8, (%[out])\n"
                     :
                     : [n_idx] "r"(n_idx), [gvl] "r"(gvl), [codes] "r"(codes),
                       [dict] "r"(dict), [out] "r"(out)
                     : "v2", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
                       "v15", "memory");
    }

    pong ^= 1;
    codes += n_idx;
    out += gvl;
    rem -= gvl;
  }
}

void dictdecode_rvv(float *out, const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d) {
  // Byte stride between consecutive records in an output column.
  const unsigned int stride_b = d * sizeof(float);
  const unsigned int sh = __builtin_ctz(stride_b);

  while (n_codes > 0) {
    // Chunk size = codes per gather column (VLMAX = 1024 at e32/m8).
    size_t c;
    asm volatile("vsetvli %[c], %[n], e32, m8, ta, ma"
                 : [c] "=r"(c)
                 : [n] "r"(n_codes));

    // Build 32-bit byte offsets once per chunk: offs[i] = code[i] << sh.
    // Reused by all D column gathers. vwaddu widens e16/m4 -> e32/m8.
    asm volatile("vsetvli zero, %[c], e16, m4, ta, ma\n"
                 "vle16.v v4, (%[codes])\n"
                 "vwaddu.vx v8, v4, zero\n" // zero-extend u16 -> u32
                 "vsetvli zero, %[c], e32, m8, ta, ma\n"
                 "vsll.vx v8, v8, %[sh]\n" // * D*4 B per entry
                 :
                 : [c] "r"(c), [codes] "r"(codes), [sh] "r"(sh)
                 : "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
                   "v13", "v14", "v15", "memory");

    // Gather one slot lane per vluxei32 (the base pointer absorbs the lane
    // offset), then interleave via strided stores. Two m8 data groups
    // (v16/v24) ping-pong across the column loop to avoid WAR stalls.
    const float *dcol = dict;
    float *ocol = out;
    if (d == 1) {
      // One element per code: single gather lane, contiguous output.
      asm volatile("vluxei32.v v16, (%[d0]), v8\n"
                   "vse32.v v16, (%[o0])\n"
                   :
                   : [d0] "r"(dcol), [o0] "r"(ocol)
                   : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                     "memory");
      codes += c;
      out += c;
      n_codes -= c;
      continue;
    }
    for (unsigned int f = 0; f < d; f += 2) {
      asm volatile("vluxei32.v v16, (%[d0]), v8\n"
                   "vsse32.v v16, (%[o0]), %[str]\n"
                   "vluxei32.v v24, (%[d1]), v8\n"
                   "vsse32.v v24, (%[o1]), %[str]\n"
                   :
                   : [d0] "r"(dcol), [d1] "r"(dcol + 1), [o0] "r"(ocol),
                     [o1] "r"(ocol + 1), [str] "r"((uint64_t)stride_b)
                   : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
                     "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
                     "memory");
      dcol += 2;
      ocol += 2;
    }

    codes += c;
    out += c * d;
    n_codes -= c;
  }
}

void dictdecode_vle(float *out, const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d) {
  const unsigned int dsh = __builtin_ctz(d); // code -> element offset shift

  // D is loop-invariant: one vsetvli for the whole decode. LMUL from the
  // RUNTIME register capacity (hardcoded VLEN thresholds silently clamp
  // vl on smaller-VLEN configs — half the block never loads).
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
  for (; d <= epr && i + 4 <= n_codes; i += 4) {
    const float *s0 = dict + ((size_t)codes[i + 0] << dsh);
    const float *s1 = dict + ((size_t)codes[i + 1] << dsh);
    const float *s2 = dict + ((size_t)codes[i + 2] << dsh);
    const float *s3 = dict + ((size_t)codes[i + 3] << dsh);
    asm volatile("vle32.v v1, (%[s0])\n"
                 "vse32.v v1, (%[o0])\n"
                 "vle32.v v2, (%[s1])\n"
                 "vse32.v v2, (%[o1])\n"
                 "vle32.v v3, (%[s2])\n"
                 "vse32.v v3, (%[o2])\n"
                 "vle32.v v4, (%[s3])\n"
                 "vse32.v v4, (%[o3])\n"
                 :
                 : [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [s3] "r"(s3),
                   [o0] "r"(out), [o1] "r"(out + d), [o2] "r"(out + 2 * d),
                   [o3] "r"(out + 3 * d)
                 : "v1", "v2", "v3", "v4", "memory");
    out += 4 * d;
  }

  for (; i < n_codes; ++i) {
    const float *s = dict + ((size_t)codes[i] << dsh);
    asm volatile("vle32.v v8, (%[s])\n"
                 "vse32.v v8, (%[o])\n"
                 :
                 : [s] "r"(s), [o] "r"(out)
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
                   "memory");
    out += d;
  }
}
