#!/usr/bin/env python3
"""Measure Q8_0 (per-32-block symmetric int8) error against float32 forward pass.

This is the design study behind the Q8_0 gate: it quantises exactly as the C
kernel will (per-block float scale, int8 values, int32 dot products), then
reports the worst logit delta and argmax agreement over ALL frozen samples.
Nothing here ships in the kernel; it exists so the gate constant is empirical.
"""

import json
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
    header = struct.unpack_from("<5I", raw, 0)
    magic, version, inputs, hidden, outputs = header
    assert (magic, version, inputs, hidden, outputs) == (
        0x41494D4C, 1, INPUTS, HIDDEN, OUTPUTS
    ), header
    off = 20
    w1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN * INPUTS, offset=off).reshape(HIDDEN, INPUTS)
    off += HIDDEN * INPUTS * 4
    b1 = np.frombuffer(raw, dtype="<f4", count=HIDDEN, offset=off)
    off += HIDDEN * 4
    w2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS * HIDDEN, offset=off).reshape(OUTPUTS, HIDDEN)
    off += OUTPUTS * HIDDEN * 4
    b2 = np.frombuffer(raw, dtype="<f4", count=OUTPUTS, offset=off)
    return w1, b1, w2, b2


def load_samples(path):
    raw = path.read_bytes()
    magic, version, count, reserved = struct.unpack_from("<4I", raw, 0)
    assert (magic, version, reserved) == (0x504D4153, 1, 0)
    samples = []
    off = 16
    for _ in range(count):
        label = struct.unpack_from("<I", raw, off)[0]
        off += 4
        pixels = np.frombuffer(raw, dtype="<f4", count=INPUTS, offset=off)
        off += INPUTS * 4
        samples.append((label, pixels))
    return samples


def quant_block(vec):
    """Return (scale, int8[block]) for one Q8_0 block."""
    amax = float(np.max(np.abs(vec)))
    if amax == 0.0:
        return 0.0, np.zeros(len(vec), dtype=np.int8)
    scale = amax / 127.0
    q = np.clip(np.round(vec / scale), -127, 127).astype(np.int8)
    return scale, q


def quant_vector(mat):
    """Quantise each row; return (scales[R,blocks], codes[R,N] as int16)."""
    rows, n = mat.shape
    nblocks = (n + BLOCK - 1) // BLOCK
    scales = np.zeros((rows, nblocks), dtype=np.float32)
    codes = np.zeros((rows, n), dtype=np.int16)
    for r in range(rows):
        for b in range(nblocks):
            start = b * BLOCK
            end = min(start + BLOCK, n)
            scale, q = quant_block(mat[r, start:end])
            scales[r, b] = scale
            codes[r, start:end] = q
    return scales, codes


def quant_matvec(scale_w, code_w, scale_x, code_x, n):
    """Per-block int32 dot products, dequantised block by block."""
    nblocks = (n + BLOCK - 1) // BLOCK
    total = 0.0
    for b in range(nblocks):
        start = b * BLOCK
        end = min(start + BLOCK, n)
        dot = int(np.dot(code_w[start:end], code_x[start:end]))
        total += float(scale_w[b]) * float(scale_x[b]) * dot
    return total


def float_forward(w1, b1, w2, b2, x):
    h = np.maximum(w1 @ x + b1, 0.0)
    return w2 @ h + b2


def q8_forward(qw1, qb1, qw2, qb2, qx):
    scales_w1, codes_w1 = qw1
    scales_w2, codes_w2 = qw2
    h = np.empty(HIDDEN, dtype=np.float32)
    for r in range(HIDDEN):
        v = quant_matvec(scales_w1[r], codes_w1[r], qx[0][0], qx[1][0], INPUTS) + float(qb1[r])
        h[r] = max(v, 0.0)
    scales_h, codes_h = quant_vector(h.reshape(1, HIDDEN))
    out = np.empty(OUTPUTS, dtype=np.float32)
    for r in range(OUTPUTS):
        out[r] = quant_matvec(scales_w2[r], codes_w2[r], scales_h[0], codes_h[0], HIDDEN) + float(qb2[r])
    return out


def main():
    w1, b1, w2, b2 = load_model(MODEL)
    samples = load_samples(SAMPLES)
    print(f"model={MODEL} samples={SAMPLES} count={len(samples)}")

    qw1 = quant_vector(w1)
    qw2 = quant_vector(w2)
    # biases stay float32 (matching the C kernel design)

    worst_diff = 0
    mismatches = 0
    worst_example = None
    for label, x in samples:
        ref = float_forward(w1, b1, w2, b2, x)
        qx = quant_vector(x.reshape(1, INPUTS))
        got = q8_forward(qw1, b1, qw2, b2, qx)
        diff = int(np.max(np.abs(ref - got)) * 1_000_000)
        if diff > worst_diff:
            worst_diff = diff
            worst_example = (label, int(np.argmax(ref)), int(np.argmax(got)))
        if int(np.argmax(ref)) != int(np.argmax(got)):
            mismatches += 1

    print(f"worst scaled logit diff = {worst_diff} (i.e. {worst_diff / 1e6:.6f})")
    print(f"worst example (label, float_argmax, q8_argmax) = {worst_example}")
    print(f"argmax mismatches = {mismatches}/{len(samples)}")
    print(f"recommended Q8 gate (2x headroom) = {2 * worst_diff}")

    # Calibration input used by the dispatcher, reproduced exactly.
    state = 0xC0FFEE
    cal = np.empty(INPUTS, dtype=np.float32)
    for i in range(INPUTS):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        cal[i] = (30 + ((state >> 8) & 0x7F)) / 255.0
    ref = float_forward(w1, b1, w2, b2, cal)
    got = q8_forward(qw1, b1, qw2, b2, quant_vector(cal.reshape(1, INPUTS)))
    print(f"calibration: diff={int(np.max(np.abs(ref-got))*1e6)} "
          f"float_argmax={int(np.argmax(ref))} q8_argmax={int(np.argmax(got))}")


if __name__ == "__main__":
    main()
