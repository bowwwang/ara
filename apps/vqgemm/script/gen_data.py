#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Bowen Wang, ETH Zurich
#
# Data generator for the VQ-GEMM benchmark.
# C = A @ dequant(B): A=[MxK] fp16, B=[KxN] vector-quantized with two
# additive codebooks of CB_N entries x D fp16 elements, uint8 indices,
# one fp16 scale per B row.
# args: M N K D [CB_N]

import numpy as np
import sys

def emit(name, array, alignment='8'):
  print(".global %s" % name)
  print(".balign " + alignment)
  print("%s:" % name)
  bs = array.tobytes()
  if len(bs) % 4:
    bs = bs + b'\x00' * (4 - len(bs) % 4)
  for i in range(0, len(bs), 4):
    s = ""
    for n in range(4):
      s += "%02x" % bs[i+3-n]
    print("    .word 0x%s" % s)

if len(sys.argv) >= 5:
  M = int(sys.argv[1])
  N = int(sys.argv[2])
  K = int(sys.argv[3])
  D = int(sys.argv[4])
  CB_N = int(sys.argv[5]) if len(sys.argv) > 5 else 128
else:
  print("Error. Give me at least four arguments: M N K D [CB_N]")
  sys.exit(1)

assert N % D == 0, "N must be a multiple of the block length D"
groups = N // D

np.random.seed(42)  # reproducible data and golden results

A      = (np.random.randn(M, K) * 0.5).astype(np.float16)
cb0    = (np.random.randn(CB_N, D) * 0.5).astype(np.float16)
cb1    = (np.random.randn(CB_N, D) * 0.5).astype(np.float16)
idx0   = np.random.randint(0, CB_N, size=(K, groups)).astype(np.uint8)
idx1   = np.random.randint(0, CB_N, size=(K, groups)).astype(np.uint8)
scales = (np.random.rand(K) * 1.0 + 0.5).astype(np.float16)

# Reconstruct B and compute the golden result in fp32, then cast
B = np.zeros((K, N), dtype=np.float32)
for k in range(K):
    row = (cb0[idx0[k]].astype(np.float32) +
           cb1[idx1[k]].astype(np.float32)).reshape(N)
    B[k] = row * np.float32(scales[k])

G = (A.astype(np.float32) @ B).astype(np.float16)
C = np.zeros((M, N), dtype=np.float16)
Bwork = np.zeros((K, N), dtype=np.float16)

print(".section .data,\"aw\",@progbits")
emit("M",      np.array(M,    dtype=np.uint64))
emit("N",      np.array(N,    dtype=np.uint64))
emit("K",      np.array(K,    dtype=np.uint64))
emit("D",      np.array(D,    dtype=np.uint64))
emit("CB_N",   np.array(CB_N, dtype=np.uint64))
emit("a",      A,      'NR_LANES*4')
emit("cb0",    cb0,    'NR_LANES*4')
emit("cb1",    cb1,    'NR_LANES*4')
emit("idx0",   idx0,   'NR_LANES*4')
emit("idx1",   idx1,   'NR_LANES*4')
emit("scales", scales, 'NR_LANES*4')
emit("c",      C,      'NR_LANES*4')
emit("b_work", Bwork,  'NR_LANES*4')
emit("g",      G,      'NR_LANES*4')
