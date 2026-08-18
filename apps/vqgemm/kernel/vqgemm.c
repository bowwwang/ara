// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VQ-GEMM kernels ported from Spatz hp-vqmatmul/hp-vqgemv. Two additive
// codebooks (cb0 + cb1), uint8 entry indices, one fp16 scale per B row.
// RVV baseline fetches each codebook entry with a short unit-stride vle16
// (vl = cb_d); the VLXBLK variant gathers many entries per instruction with
// vlxblkei8.v after configuring the block length once with vsetblklen.

#include "vqgemm.h"
#include <stddef.h>

void vq_gemv_vlxblk(f16 *c, const f16 *a, const f16 *b_cb0, const f16 *b_cb1,
                    const uint8_t *b_idx0, const uint8_t *b_idx1,
                    const f16 *b_scales, unsigned int K, unsigned int N,
                    unsigned int cb_d) {
  const unsigned int groups = N / cb_d;
  if (groups == 0)
    return;

  register const f16 *cb0_reg asm("t2") = b_cb0;
  register const f16 *cb1_reg asm("t3") = b_cb1;
  asm volatile("" ::"r"(cb0_reg), "r"(cb1_reg));
  asm volatile("vsetblklen %0" ::"r"(cb_d));

  for (unsigned int g = 0; g < groups;) {
    size_t gvl;
    asm volatile("vsetvli %[gvl], %[vl], e16, m4, ta, ma"
                 : [gvl] "=r"(gvl)
                 : [vl] "r"((groups - g) * cb_d));

    const unsigned int group_vl = gvl / cb_d;
    asm volatile("vmv.v.x v0, zero" ::: "v0");

    for (unsigned int k = 0; k < K; ++k) {
      float av;
      float scale;
      asm volatile("flh %[av], 0(%[a])" : [av] "=f"(av) : [a] "r"(a + k));
      asm volatile("flh %[s], 0(%[scale])"
                   : [s] "=f"(scale)
                   : [scale] "r"(b_scales + k));

      asm volatile("vsetvli zero, %[group_vl], e8, m2, ta, ma\n"
                   "vle8.v v28, (%[idx0])\n"
                   "vle8.v v30, (%[idx1])\n"
                   "vsetvli zero, %[gvl], e16, m4, ta, ma\n"
                   "vlxblkei8.v v16, (%[cb0]), v28\n"
                   "vlxblkei8.v v20, (%[cb1]), v30\n"
                   "vfadd.vv v16, v16, v20\n"
                   "vfmul.vf v16, v16, %[scale]\n"
                   "vfmacc.vf v0, %[av], v16\n"
                   :
                   : [group_vl] "r"(group_vl), [gvl] "r"(gvl),
                     [idx0] "r"(b_idx0 + k * groups + g),
                     [idx1] "r"(b_idx1 + k * groups + g),
                     [cb0] "r"(cb0_reg), [cb1] "r"(cb1_reg),
                     [scale] "f"(scale), [av] "f"(av)
                   : "v16", "v20", "v28", "v30", "memory");
    }

    asm volatile("vse16.v v0, (%0)" ::"r"(c + g * cb_d) : "memory");
    g += group_vl;
  }
}

void vq_gemv_rvv(f16 *c, const f16 *a, const f16 *b_cb0, const f16 *b_cb1,
                 const uint8_t *b_idx0, const uint8_t *b_idx1,
                 const f16 *b_scales, unsigned int K, unsigned int N,
                 unsigned int cb_d) {
  const unsigned int groups = N / cb_d;
  if (groups == 0)
    return;

  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(cb_d));

  for (unsigned int g = 0; g < groups; ++g) {
    asm volatile("vmv.v.x v0, zero" ::: "v0");

    for (unsigned int k = 0; k < K; ++k) {
      const unsigned int idx = k * groups + g;
      const f16 *cb0 = b_cb0 + ((unsigned int)b_idx0[idx] * cb_d);
      const f16 *cb1 = b_cb1 + ((unsigned int)b_idx1[idx] * cb_d);
      float av;
      float scale;

      asm volatile("flh %[av], 0(%[a])" : [av] "=f"(av) : [a] "r"(a + k));
      asm volatile("flh %[s], 0(%[scale])"
                   : [s] "=f"(scale)
                   : [scale] "r"(b_scales + k));

      asm volatile("vle16.v v16, (%[cb0])\n"
                   "vle16.v v20, (%[cb1])\n"
                   "vfadd.vv v16, v16, v20\n"
                   "vfmul.vf v16, v16, %[scale]\n"
                   "vfmacc.vf v0, %[av], v16\n"
                   :
                   : [cb0] "r"(cb0), [cb1] "r"(cb1), [scale] "f"(scale),
                     [av] "f"(av)
                   : "v16", "v20", "memory");
    }

    asm volatile("vse16.v v0, (%0)" ::"r"(c + g * cb_d) : "memory");
  }
}

void vq_dequant_vlxblk(f16 *b, const f16 *b_cb0, const f16 *b_cb1,
                       const uint8_t *b_idx0, const uint8_t *b_idx1,
                       const f16 *b_scales, unsigned int K, unsigned int N,
                       unsigned int cb_d) {
  const unsigned int groups = N / cb_d;
  if (groups == 0)
    return;

  register const f16 *cb0_reg asm("t2") = b_cb0;
  register const f16 *cb1_reg asm("t3") = b_cb1;
  asm volatile("" ::"r"(cb0_reg), "r"(cb1_reg));
  asm volatile("vsetblklen %0" ::"r"(cb_d));

  for (unsigned int k = 0; k < K; ++k) {
    const uint8_t *idx0 = b_idx0 + k * groups;
    const uint8_t *idx1 = b_idx1 + k * groups;
    f16 *b_row = b + k * N;
    float scale;
    asm volatile("flh %[s], 0(%[scale])"
                 : [s] "=f"(scale)
                 : [scale] "r"(b_scales + k));

    for (unsigned int g = 0; g < groups;) {
      size_t gvl;
      asm volatile("vsetvli %[gvl], %[vl], e16, m4, ta, ma"
                   : [gvl] "=r"(gvl)
                   : [vl] "r"((groups - g) * cb_d));

      const unsigned int group_vl = gvl / cb_d;

      asm volatile("vsetvli zero, %[group_vl], e8, m2, ta, ma\n"
                   "vle8.v v28, (%[idx0])\n"
                   "vle8.v v30, (%[idx1])\n"
                   "vsetvli zero, %[gvl], e16, m4, ta, ma\n"
                   "vlxblkei8.v v16, (%[cb0]), v28\n"
                   "vlxblkei8.v v20, (%[cb1]), v30\n"
                   "vfadd.vv v16, v16, v20\n"
                   "vfmul.vf v16, v16, %[scale]\n"
                   "vse16.v v16, (%[dst])\n"
                   :
                   : [group_vl] "r"(group_vl), [gvl] "r"(gvl),
                     [idx0] "r"(idx0 + g), [idx1] "r"(idx1 + g),
                     [cb0] "r"(cb0_reg), [cb1] "r"(cb1_reg),
                     [scale] "f"(scale), [dst] "r"(b_row + g * cb_d)
                   : "v16", "v20", "v28", "v30", "memory");

      g += group_vl;
    }
  }
}

void vq_dequant_rvv(f16 *b, const f16 *b_cb0, const f16 *b_cb1,
                    const uint8_t *b_idx0, const uint8_t *b_idx1,
                    const f16 *b_scales, unsigned int K, unsigned int N,
                    unsigned int cb_d) {
  const unsigned int groups = N / cb_d;
  if (groups == 0)
    return;

  asm volatile("vsetvli zero, %0, e16, m1, ta, ma" ::"r"(cb_d));

  for (unsigned int k = 0; k < K; ++k) {
    const uint8_t *idx0 = b_idx0 + k * groups;
    const uint8_t *idx1 = b_idx1 + k * groups;
    f16 *b_row = b + k * N;
    float scale;
    asm volatile("flh %[s], 0(%[scale])"
                 : [s] "=f"(scale)
                 : [scale] "r"(b_scales + k));

    for (unsigned int g = 0; g < groups; ++g) {
      const f16 *cb0 = b_cb0 + ((unsigned int)idx0[g] * cb_d);
      const f16 *cb1 = b_cb1 + ((unsigned int)idx1[g] * cb_d);
      f16 *dst = b_row + g * cb_d;

      asm volatile("vle16.v  v16, (%[cb0])\n"
                   "vle16.v  v20, (%[cb1])\n"
                   "vfadd.vv v16, v16, v20\n"
                   "vfmul.vf v16, v16, %[scale]\n"
                   "vse16.v  v16, (%[dst])\n"
                   :
                   : [cb0] "r"(cb0), [cb1] "r"(cb1), [dst] "r"(dst),
                     [scale] "f"(scale)
                   : "v16", "v20", "memory");
    }
  }
}

void dense_gemv_f16(f16 *c, const f16 *a, const f16 *b, unsigned int K,
                    unsigned int N) {
  for (unsigned int n = 0; n < N;) {
    size_t gvl;
    asm volatile("vsetvli %[gvl], %[vl], e16, m4, ta, ma"
                 : [gvl] "=r"(gvl)
                 : [vl] "r"(N - n));

    asm volatile("vmv.v.x v0, zero" ::: "v0");

    for (unsigned int k = 0; k < K; ++k) {
      float av;
      const f16 *b_row = b + k * N + n;

      asm volatile("flh %[av], 0(%[a])" : [av] "=f"(av) : [a] "r"(a + k));
      asm volatile("vle16.v v16, (%[b])\n"
                   "vfmacc.vf v0, %[av], v16\n"
                   :
                   : [b] "r"(b_row), [av] "f"(av)
                   : "v16", "memory");
    }

    asm volatile("vse16.v v0, (%0)" ::"r"(c + n) : "memory");
    n += gvl;
  }
}
