// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// Load-only (VRF materialization) variants of the dictdecode kernels.

#ifndef VRFLOAD_KERNEL_H
#define VRFLOAD_KERNEL_H

#include <stdint.h>

void vrfload_vlxblk(const float *dict, const uint16_t *codes,
                    unsigned int n_codes, unsigned int d);
void vrfload_rvv(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d);
void vrfload_vle(const float *dict, const uint16_t *codes,
                 unsigned int n_codes, unsigned int d);

#endif
