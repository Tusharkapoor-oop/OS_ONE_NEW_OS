#!/usr/bin/env python3
"""Verify the exact integer dot-product path of the Q8_0 kernel.

Per block: scale_w, scale_x are float32; w are int8 codes, x is a float32
activation vector. The C kernel quantises x to int8 per block, accumulates an
int32 dot product, then multiplies by scale_w*scale_x. This script simulates
that integer path and compares the final logits to float32 scalar inference.

Reports the worst scaled diff on the calibration input and on all samples, so
the C correctness gate can be set from evidence rather than guesswork.
"""

import struct
import sys
from pathlib import Path

import numpy as np

INPUTS, HIDDEN, OUTPUTS = 784, 128, 10
BLOCK = 32
MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else "build/model.bin")
SAMPLES = Path(sys.argv[2] if len(sys.argv) > 2 else "build/samples.bin")


def load_model(path):
    raw = path.read_bytes()
    magic, version, inputs, hidden, outputs = struct.unpack_from("<5I", raw, 0)
    assert (magic, version, inputs, hidden, outputs) == (0x41494D4C, 1, INPUTS, HIDDEN, OUTPUTS)
    off = 20
    w1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN*INPUTS, offset=off).reshape(HIDDEN, INPUTS); off += HIDDEN*INPUTS*4
    b1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN, offset=off); off += HIDDEN*4
    w2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS*HIDDEN, offset=off).reshape(OUTPUTS, HIDDEN); off += OUTPUTS*HIDDEN*4
    b2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS, offset=off)
    return w1, b1, w2, b2


def load_samples(path):
    raw = path.read_bytes()
    _, _, count, _ = struct.unpack_from("<4I", raw, 0)
    out = []
    off = 16
    for _ in range(count):
        label = struct.unpack_from("<I", raw, off)[0]; off += 4
        pixels = np.frombuffer(raw, dtype="<f4", count=INPUTS, offset=off).copy(); off += INPUTS*4
        out.append((label, pixels))
    return out


def quantise(mat, block=BLOCK):
    """Return scales[R, nblocks], codes[R, n] (float32 scales, int16 codes)."""
    rows, n = mat.shape
    nblocks = (n + block - 1) // block
    scales = np.zeros((rows, nblocks), dtype=np.float32)
    codes = np.zeros((rows, n), dtype=np.int16)
    for r in range(rows):
        for b in range(nblocks):
            s, e = b*block, min(b*block+block, n)
            amax = float(np.max(np.abs(mat[r, s:e])))
            if amax == 0.0:
                continue
            scales[r, b] = np.float32(amax / 127.0)
            codes[r, s:e] = np.clip(np.round(mat[r, s:e] / scales[r, b]), -127, 127).astype(np.int16)
    return scales, codes


def q8_matvec(scales_w, codes_w, x, n, block=BLOCK):
    """Quantise x per block, int32 dot, dequantise per block. Returns float64."""
    nblocks = (n + block - 1) // block
    code_x = np.zeros(n, dtype=np.int16)
    scale_x = np.zeros(nblocks, dtype=np.float32)
    for b in range(nblocks):
        s, e = b*block, min(b*block+block, n)
        amax = float(np.max(np.abs(x[s:e])))
        if amax == 0.0:
            continue
        scale_x[b] = np.float32(amax / 127.0)
        code_x[s:e] = np.clip(np.round(x[s:e] / scale_x[b]), -127, 127).astype(np.int16)
    total = 0.0
    for b in range(nblocks):
        s, e = b*block, min(b*block+block, n)
        dot = int(np.dot(codes_w[s:e], code_x[s:e]))
        total += float(scales_w[b]) * float(scale_x[b]) * dot
    return total


def float_forward(w1, b1, w2, b2, x):
    return w2 @ np.maximum(w1 @ x + b1, 0.0) + b2


def q8_int_forward(qw1, b1, qw2, b2, x):
    sw1, cw1 = qw1
    sw2, cw2 = qw2
    h = np.empty(HIDDEN, dtype=np.float32)
    for r in range(HIDDEN):
        h[r] = max(q8_matvec(sw1[r], cw1[r], x, INPUTS) + float(b1[r]), 0.0)
    out = np.empty(OUTPUTS, dtype=np.float32)
    for r in range(OUTPUTS):
        out[r] = q8_matvec(sw2[r], cw2[r], h, HIDDEN) + float(b2[r])
    return out


def main():
    w1, b1, w2, b2 = load_model(MODEL)
    samples = load_samples(SAMPLES)
    qw1, qw2 = quantise(w1), quantise(w2)
    worst, mism = 0, 0
    for label, x in samples:
        ref = float_forward(w1, b1, w2, b2, x)
        got = q8_int_forward(qw1, b1, qw2, b2, x)
        diff = int(np.max(np.abs(ref - got)) * 1e6)
        worst = max(worst, diff)
        mism += int(np.argmax(ref) != np.argmax(got))
    print(f"ALL SAMPLES: worst scaled diff={worst} ({worst/1e6:.6f}) argmax mismatches={mism}/{len(samples)}")

    state = 0xC0FFEE
    cal = np.empty(INPUTS, dtype=np.float32)
    for i in range(INPUTS):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        cal[i] = (30 + ((state >> 8) & 0x7F)) / 255.0
    ref = float_forward(w1, b1, w2, b2, cal)
    got = q8_int_forward(qw1, b1, qw2, b2, cal)
    diff = int(np.max(np.abs(ref - got)) * 1e6)
    print(f"CALIBRATION: scaled diff={diff} ({diff/1e6:.6f}) ref_argmax={int(np.argmax(ref))} q8_argmax={int(np.argmax(got))}")
    print(f"Recommended gate (2x calibration, rounded up to 1e6) = {max(1000000, 2*diff)}")


if __name__ == "__main__":
    main()
