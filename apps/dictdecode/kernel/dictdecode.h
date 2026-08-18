// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// Dictionary decompression kernels (uint16 codes, D x fp32 slots, D a
// RUNTIME power of two, 4 <= D <= 128):
//   out[i*D .. i*D+D-1] = dict[code[i]*D .. code[i]*D+D-1]
// Three variants: custom VLXBLK indexed block gather, plain-RVV vluxei32
// element gather (column decomposition), and a scalar-driven unit-stride
// vle32/vse32 loop (the canonical large-block alternative).

#ifndef DICTDECODE_KERNEL_H
#define DICTDECODE_KERNEL_H

#include <stdint.h>

void dictdecode_vlxblk(float *out, const float *dict, const uint16_t *codes,
                       unsigned int n_codes, unsigned int d);
void dictdecode_rvv(float *out, const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d);
void dictdecode_vle(float *out, const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d);

#endif
