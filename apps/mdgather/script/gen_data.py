#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and University of Bologna.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Bowen Wang, ETH Zurich
#
# Data generator for the mdgather benchmark: molecular-dynamics cluster-pair
# gather (GROMACS-style cluster-pair algorithm, Pall et al. 2020), ported
# from the Spatz sp-mdgather benchmark.
#
# Atoms are grouped in clusters of 4. Coordinates are stored cluster-blocked
# in the padded "xyzq" X4 layout: per cluster c, 64 bytes at coords + c*64:
#   x[4] fp32 | y[4] fp32 | z[4] fp32 | q[4] fp32
# A pair list gives, for each i-cluster, LIST j-cluster indices (uint16).
#
# The golden model computes, for every i-atom against every atom of every
# listed j-cluster, the SIMPLIFIED FMA-only pair force (no div/sqrt):
#   dx = xi - xj; dy = yi - yj; dz = zi - zj
#   r2 = dx*dx + dy*dy + dz*dz
#   w  = max(CUT2 - r2, 0)
#   s  = qj * w * w
#   fx_i += s*dx; fy_i += s*dy; fz_i += s*dz
# accumulated in numpy float64 and cast to float32 at the end.
#
# Besides the raw pair list, an EXPANDED per-element index array is emitted
# for the plain-RVV (vluxei32) baseline: one uint16 entry per gathered
# ELEMENT (LIST*4 per i-cluster) with value
#   pairlist[c][j]*16 + lane   (lane = 0..3)
# i.e. the 16-byte-field-granular element index. The baseline kernel loads
# it with vle16 INSIDE the timed region (its 4x larger index traffic is
# charged fairly), widens it to e32 and shifts by 2 to obtain byte offsets
#   cluster*64 + lane*4.
#
# args: NC LIST [CUT2 BOX]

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

if len(sys.argv) >= 3:
  NC = int(sys.argv[1])
  LIST = int(sys.argv[2])
  CUT2 = float(sys.argv[3]) if len(sys.argv) > 3 else 4.5
  BOX = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
else:
  print("Error. Give me at least two arguments: NC LIST [CUT2 BOX]")
  sys.exit(1)

# The expanded element indices (cluster*16 + lane) must fit in uint16.
assert NC * 16 <= 65536, "NC too large for uint16 element indices"
assert NC >= 2, "Need at least two clusters"

np.random.seed(42)  # reproducible data and golden results

# Coordinates in a box, charges in [0.5, 1.5], fp32, xyzq layout.
coords = np.empty((NC, 4, 4), dtype=np.float32)
coords[:, 0:3, :] = np.random.uniform(
    0.0, BOX, size=(NC, 3, 4)).astype(np.float32)
coords[:, 3, :] = np.random.uniform(
    0.5, 1.5, size=(NC, 4)).astype(np.float32)

# Pair list: LIST random j-cluster ids != self per i-cluster.
r = np.random.randint(0, NC - 1, size=(NC, LIST))
self_ids = np.arange(NC)[:, None]
pairlist = (r + (r >= self_ids)).astype(np.uint16)
assert np.all(pairlist != self_ids)

# Expanded per-element indices for the RVV baseline (see header comment).
pairlist_exp = (
    (pairlist.astype(np.uint32) * 16)[:, :, None]
    + np.arange(4, dtype=np.uint32)[None, None, :]
).reshape(NC, LIST * 4).astype(np.uint16)

# Golden forces in float64, cast to float32 at the very end.
c64 = coords.astype(np.float64)
x, y, z, q = c64[:, 0, :], c64[:, 1, :], c64[:, 2, :], c64[:, 3, :]
pl = pairlist.astype(np.int64)
xj, yj, zj, qj = x[pl], y[pl], z[pl], q[pl]  # [NC, LIST, 4]

# [NC, 4(i-atom), LIST, 4(j-atom)]
dx = x[:, :, None, None] - xj[:, None, :, :]
dy = y[:, :, None, None] - yj[:, None, :, :]
dz = z[:, :, None, None] - zj[:, None, :, :]
r2 = dx * dx + dy * dy + dz * dz
w = np.maximum(np.float64(CUT2) - r2, 0.0)
s = qj[:, None, :, :] * w * w

golden = np.stack(
    [(s * dx).sum(axis=(2, 3)),
     (s * dy).sum(axis=(2, 3)),
     (s * dz).sum(axis=(2, 3))],
    axis=-1,
).astype(np.float32)  # [NC, 4, 3]

forces = np.zeros((NC, 4, 3), dtype=np.float32)

print(".section .data,\"aw\",@progbits")
emit("NC",           np.array(NC,   dtype=np.uint64))
emit("LIST",         np.array(LIST, dtype=np.uint64))
emit("CUT2",         np.array(CUT2, dtype=np.float32))
# VLXBLK gathers 16-B field blocks from coords: keep the base aligned to
# the full 64-B cluster record (defensive; 16 B is the hard requirement).
emit("coords",       coords,       'NR_LANES*16')
emit("pairlist",     pairlist,     'NR_LANES*4')
emit("pairlist_exp", pairlist_exp, 'NR_LANES*4')
emit("forces",       forces,       'NR_LANES*4')
emit("golden",       golden,       'NR_LANES*4')
