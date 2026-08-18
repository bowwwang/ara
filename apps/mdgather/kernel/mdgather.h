// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich
//
// MD cluster-pair gather kernels (GROMACS-style cluster-pair algorithm),
// fp32, ported from the Spatz sp-mdgather benchmark. Two variants: custom
// VLXBLK indexed block gather vs. plain-RVV vluxei32 element gather.

#ifndef MDGATHER_KERNEL_H
#define MDGATHER_KERNEL_H

#include <stdint.h>

// pairlist: NC x LIST uint16 j-cluster indices.
void mdgather_vlxblk(float *forces, const float *coords,
                     const uint16_t *pairlist, const unsigned int NC,
                     const unsigned int LIST, const float cut2);

// pairlist_exp: NC x LIST*4 uint16 expanded per-element indices
// (cluster*16 + lane), built by the data generator.
void mdgather_rvv(float *forces, const float *coords,
                  const uint16_t *pairlist_exp, const unsigned int NC,
                  const unsigned int LIST, const float cut2);

#endif
