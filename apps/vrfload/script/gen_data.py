#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Bowen Wang, ETH Zurich
#
# Data generator for the dictdecode benchmark (database dictionary
# decompression, port of the Spatz sp-dictdecode benchmark with a runtime
# slot width D): a column of N_CODES uint16 codes indexes a dictionary of
# K fixed-width entries (D x fp32 each); decoding materializes the values
# column:
#   out[i*D .. i*D+D-1] = dict[code[i]*D .. code[i]*D+D-1]
# The golden output is a pure numpy gather (bit-exact fp32 copy; the
# benchmark verifies with an exact bit match).
#
# args: N_CODES K D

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

if len(sys.argv) >= 4:
  N_CODES = int(sys.argv[1])
  K = int(sys.argv[2])
  D = int(sys.argv[3])
else:
  print("Error. Give me three arguments: N_CODES K D")
  sys.exit(1)

assert D >= 1 and (D & (D - 1)) == 0, "D must be a power of two >= 1"
assert K <= 65536, "K exceeds the uint16 code width"
assert N_CODES % 4 == 0, "N_CODES must be a multiple of 4"

np.random.seed(42)  # reproducible data and golden results

# Dictionary: K entries of D fp32 (a decimal/date record slot each).
dict_vals = np.random.randn(K, D).astype(np.float32)
# Codes: uniform in [0, K).
codes = np.random.randint(0, K, size=N_CODES).astype(np.uint16)
# Golden: materialized values column (pure gather, no arithmetic).
golden = dict_vals[codes].reshape(-1)
out = np.zeros(N_CODES * D, dtype=np.float32)

print(".section .data,\"aw\",@progbits")
emit("N_CODES",    np.array(N_CODES, dtype=np.uint64))
emit("K",          np.array(K,       dtype=np.uint64))
emit("D",          np.array(D,       dtype=np.uint64))
# VLXBLK requires the dictionary base to be aligned to the block size
# (D*4 bytes): .balign 128 covers every supported D up to 32.
emit("dict",       dict_vals, '128')
emit("codes",      codes,     'NR_LANES*4')
emit("out",        out,       'NR_LANES*4')
emit("golden_out", golden,    'NR_LANES*4')
