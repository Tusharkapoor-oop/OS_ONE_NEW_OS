#!/usr/bin/env python3
"""Final Q8_0 design confirmation: weight-only Q8_0 with float activations.

The C kernel will quantise float32 weights into per-32-block int8 codes + float
scales (cached once), then compute each partial sum as
    scale[b] * sum((float)code[i] * input[i])
which is exactly dequantised-weight x float-activation matvec in float32.

This prints the worst scaled logit diff over all samples AND the calibration
input, so the dedicated Q8 correctness gate can be set from measured evidence.
"""

import struct, sys
from pathlib import Path
import numpy as np

INPUTS, HIDDEN, OUTPUTS = 784, 128, 10
BLOCK = 32
MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else "build/model.bin")
SAMPLES = Path(sys.argv[2] if len(sys.argv) > 2 else "build/samples.bin")


def load_model(path):
    raw = path.read_bytes(); off = 20
    w1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN*INPUTS, offset=off).reshape(HIDDEN, INPUTS); off += HIDDEN*INPUTS*4
    b1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN, offset=off); off += HIDDEN*4
    w2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS*HIDDEN, offset=off).reshape(OUTPUTS, HIDDEN); off += OUTPUTS*HIDDEN*4
    b2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS, offset=off)
    return w1, b1, w2, b2


def load_samples(path):
    raw = path.read_bytes(); _, _, count, _ = struct.unpack_from("<4I", raw, 0)
    out, off = [], 16
    for _ in range(count):
        label = struct.unpack_from("<I", raw, off)[0]; off += 4
        px = np.frombuffer(raw, dtype="<f4", count=INPUTS, offset=off).copy(); off += INPUTS*4
        out.append((label, px))
    return out


def quantise(mat, block=BLOCK):
    rows, n = mat.shape; nb = (n+block-1)//block
    scales = np.zeros((rows, nb), dtype=np.float32); codes = np.zeros((rows, n), dtype=np.int16)
    for r in range(rows):
        for b in range(nb):
            s, e = b*block, min(b*block+block, n); amax = float(np.max(np.abs(mat[r, s:e])))
            if amax == 0.0: continue
            sc = np.float32(amax/127.0); scales[r, b] = sc
            codes[r, s:e] = np.clip(np.round(mat[r, s:e]/sc), -127, 127).astype(np.int16)
    return scales, codes


def q8_matvec(scales, codes, x, n, block=BLOCK):
    """Exactly what the C kernel computes: per-block scale * int-code/float-x dot."""
    total = 0.0
    for b in range(0, n, block):
        e = min(b+block, n); idx = b//block
        partial = float(np.dot(codes[b:e], x[b:e]))
        total += float(scales[idx]) * partial
    return total


def q8_forward(qw1, b1, qw2, b2, x):
    h = np.empty(HIDDEN, dtype=np.float32)
    for r in range(HIDDEN):
        h[r] = max(q8_matvec(qw1[0][r], qw1[1][r], x, INPUTS) + float(b1[r]), 0.0)
    out = np.empty(OUTPUTS, dtype=np.float32)
    for r in range(OUTPUTS):
        out[r] = q8_matvec(qw2[0][r], qw2[1][r], h, HIDDEN) + float(b2[r])
    return out


def fwd(w1, b1, w2, b2, x):
    return w2 @ np.maximum(w1 @ x + b1, 0.0) + b2


def main():
    w1, b1, w2, b2 = load_model(MODEL); samples = load_samples(SAMPLES)
    qw1, qw2 = quantise(w1), quantise(w2)
    worst, mism = 0, 0
    for label, x in samples:
        ref = fwd(w1, b1, w2, b2, x); got = q8_forward(qw1, b1, qw2, b2, x)
        diff = int(np.max(np.abs(ref-got))*1e6); worst = max(worst, diff)
        mism += int(np.argmax(ref) != np.argmax(got))
    print(f"ALL SAMPLES: worst_scaled_diff={worst} argmax_mismatches={mism}/{len(samples)}")

    state = 0xC0FFEE; cal = np.empty(INPUTS, dtype=np.float32)
    for i in range(INPUTS):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        cal[i] = (30 + ((state >> 8) & 0x7F)) / 255.0
    ref = fwd(w1, b1, w2, b2, cal); got = q8_forward(qw1, b1, qw2, b2, cal)
    diff = int(np.max(np.abs(ref-got))*1e6)
    print(f"CALIBRATION: scaled_diff={diff} ref_argmax={int(np.argmax(ref))} q8_argmax={int(np.argmax(got))}")
    print(f"Recommended Q8 gate (2x worst, rounded) = {max(200000, 2*worst)}")


if __name__ == "__main__": main()
