#!/usr/bin/env python3
"""Explore Q8_0 variants to find one that preserves argmax on the real model.

Candidates:
  A. weights Q8_0 (per-32 block), activations float32
  B. weights Q8_0 + activations Q8_0, but per-ROW scale for the whole row
  C. weights int8 per-row scale (not per-block), activations float32
Reports worst scaled logit diff and argmax agreement over all frozen samples.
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
    magic, version, count, reserved = struct.unpack_from("<4I", raw, 0)
    out = []
    off = 16
    for _ in range(count):
        label = struct.unpack_from("<I", raw, off)[0]; off += 4
        pixels = np.frombuffer(raw, dtype="<f4", count=INPUTS, offset=off).copy(); off += INPUTS*4
        out.append((label, pixels))
    return out


def q8_row(vec):
    amax = float(np.max(np.abs(vec)))
    if amax == 0.0:
        return 0.0, np.zeros(len(vec), dtype=np.int16)
    scale = amax / 127.0
    return scale, np.clip(np.round(vec/scale), -127, 127).astype(np.int16)


def q8_blocks(vec, block=BLOCK):
    n = len(vec)
    scales, codes = [], np.empty(n, dtype=np.int16)
    for s in range(0, n, block):
        e = min(s+block, n)
        sc, q = q8_row(vec[s:e]); scales.append(sc); codes[s:e] = q
    return np.array(scales, dtype=np.float32), codes


def dequant_row(mat, block=BLOCK):
    """Dequantise to float32 exactly as a per-block/per-row int8 kernel would."""
    out = np.empty_like(mat, dtype=np.float32)
    for r in range(mat.shape[0]):
        for s in range(0, mat.shape[1], block):
            e = min(s+block, mat.shape[1])
            sc, q = q8_blocks(mat[r, s:e], block=block)
            out[r, s:e] = sc[0] * q
    return out


def dequant_full(mat):
    out = np.empty_like(mat, dtype=np.float32)
    for r in range(mat.shape[0]):
        sc, q = q8_row(mat[r])
        out[r] = sc * q
    return out


def eval_name(name, qw1, qw2, w1, b1, w2, b2, samples):
    worst, mism = 0, 0
    for label, x in samples:
        ref = (w2 @ np.maximum(w1 @ x + b1, 0.0) + b2)
        got = (qw2 @ np.maximum(qw1 @ x + b1, 0.0) + b2)
        diff = int(np.max(np.abs(ref - got)) * 1e6)
        worst = max(worst, diff)
        mism += int(np.argmax(ref) != np.argmax(got))
    print(f"{name:38s} worst={worst:>10d} ({worst/1e6:8.4f})  argmax mismatches={mism}/{len(samples)}")


def main():
    w1, b1, w2, b2 = load_model(MODEL)
    samples = load_samples(SAMPLES)
    print(f"model={MODEL} samples={len(samples)}")
    eval_name("A: weights Q8_0 per-32 block", dequant_row(w1), dequant_row(w2), w1, b1, w2, b2, samples)
    eval_name("C: weights int8 per-row scale", dequant_full(w1), dequant_full(w2), w1, b1, w2, b2, samples)


if __name__ == "__main__":
    main()
