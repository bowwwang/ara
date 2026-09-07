// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// Author: Bowen Wang, ETH Zurich

#ifndef BLKSTORE_H
#define BLKSTORE_H

#include <stddef.h>
#include <stdint.h>

// Indexed block store (VSXBLK): scatter n_blocks contiguous D-element blocks
// from src (source-sequential) to dest at block index idx[b]:
//   dest[idx[b]*D .. +D-1] = src[b*D .. +D-1]
void blkstore_vsxblk(float *dest, const float *src, const uint16_t *idx,
                     unsigned int n_blocks, unsigned int d);

#endif // BLKSTORE_H
