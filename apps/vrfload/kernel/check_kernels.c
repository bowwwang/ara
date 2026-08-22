// Copyright 2026 ETH Zurich and University of Bologna.
// SPDX-License-Identifier: Apache-2.0
//
// The untimed check stage reuses the dictdecode load+store kernels
// verbatim; compile them into this app as a separate translation unit.
#include "../../dictdecode/kernel/dictdecode.c"
