// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// VQ-GEMM kernels (2 additive codebooks, uint8 indices, per-row scales),
// ported from the Spatz hp-vqmatmul/hp-vqgemv benchmarks. The block length
// cb_d is a runtime parameter here (power of two; vsetblklen normalizes).

#ifndef VQGEMM_KERNEL_H
#define VQGEMM_KERNEL_H

#include <stdint.h>

typedef __fp16 f16;

// Fused: C[m][:] += sum_k A[m][k] * dequant(B[k][:]) without materializing B
void vq_gemv_rvv(f16 *c, const f16 *a, const f16 *b_cb0, const f16 *b_cb1,
                 const uint8_t *b_idx0, const uint8_t *b_idx1,
                 const f16 *b_scales, unsigned int K, unsigned int N,
                 unsigned int cb_d);
void vq_gemv_vlxblk(f16 *c, const f16 *a, const f16 *b_cb0, const f16 *b_cb1,
                    const uint8_t *b_idx0, const uint8_t *b_idx1,
                    const f16 *b_scales, unsigned int K, unsigned int N,
                    unsigned int cb_d);

// Materialized: reconstruct B[K][N] into b_work
void vq_dequant_rvv(f16 *b, const f16 *b_cb0, const f16 *b_cb1,
                    const uint8_t *b_idx0, const uint8_t *b_idx1,
                    const f16 *b_scales, unsigned int K, unsigned int N,
                    unsigned int cb_d);
void vq_dequant_vlxblk(f16 *b, const f16 *b_cb0, const f16 *b_cb1,
                       const uint8_t *b_idx0, const uint8_t *b_idx1,
                       const f16 *b_scales, unsigned int K, unsigned int N,
                       unsigned int cb_d);

// Dense fp16 GEMV used by the materialized variants (identical for both)
void dense_gemv_f16(f16 *c, const f16 *a, const f16 *b, unsigned int K,
                    unsigned int N);

#endif
