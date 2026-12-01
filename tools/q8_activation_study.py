#!/usr/bin/env python3
"""Test whether a per-VECTOR activation scale enables int8 x int8 dot products.

Per-32-block activation quantisation lost too much precision. This script tests
using ONE scale per activation vector (the whole 784- or 128-element vector),
which preserves small activations, combined with per-32-block weight Q8_0.
If argmax parity holds, the C kernel can use true integer dot products.
"""

import struct, sys
from pathlib import Path
import numpy as np

INPUTS, HIDDEN, OUTPUTS = 784, 128, 10
MODEL = Path(sys.argv[1] if len(sys.argv) > 1 else "build/model.bin")
SAMPLES = Path(sys.argv[2] if len(sys.argv) > 2 else "build/samples.bin")


def load_model(path):
    raw = path.read_bytes()
    off = 20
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


def q8_blocks(vec, block=32):
    n = len(vec); scales = []; codes = np.empty(n, dtype=np.int16)
    for s in range(0, n, block):
        e = min(s+block, n); amax = float(np.max(np.abs(vec[s:e])))
        if amax == 0.0:
            scales.append(0.0); continue
        sc = np.float32(amax/127.0); scales.append(sc)
        codes[s:e] = np.clip(np.round(vec[s:e]/sc), -127, 127).astype(np.int16)
    return np.array(scales, dtype=np.float32), codes


def q8_vector(vec):
    """Single scale for the whole vector (per-vector quantisation)."""
    amax = float(np.max(np.abs(vec)))
    if amax == 0.0:
        return 0.0, np.zeros(len(vec), dtype=np.int16)
    sc = np.float32(amax/127.0)
    return sc, np.clip(np.round(vec/sc), -127, 127).astype(np.int16)


def quantise_w(mat, block=32):
    rows, n = mat.shape; nb = (n+block-1)//block
    scales = np.zeros((rows, nb), dtype=np.float32); codes = np.zeros((rows, n), dtype=np.int16)
    for r in range(rows):
        sc, q = q8_blocks(mat[r], block)
        scales[r] = sc; codes[r] = q
    return scales, codes


def q_matvec(ws, wc, xs, xc, n, block=32):
    nb = (n+block-1)//block; total = 0.0
    for b in range(nb):
        s, e = b*block, min(b*block+block, n)
        # x uses a single scale for the whole vector
        total += float(ws[b]) * float(xs) * int(np.dot(wc[s:e], xc[s:e]))
    return total


def fwd(qw1, b1, qw2, b2, x):
    sx, cx = q8_vector(x)
    h = np.empty(HIDDEN, dtype=np.float32)
    for r in range(HIDDEN):
        h[r] = max(q_matvec(qw1[0][r], qw1[1][r], sx, cx, INPUTS) + float(b1[r]), 0.0)
    sh, ch = q8_vector(h)
    out = np.empty(OUTPUTS, dtype=np.float32)
    for r in range(OUTPUTS):
        out[r] = q_matvec(qw2[0][r], qw2[1][r], sh, ch, HIDDEN) + float(b2[r])
    return out


def main():
    w1, b1, w2, b2 = load_model(MODEL); samples = load_samples(SAMPLES)
    qw1, qw2 = quantise_w(w1), quantise_w(w2)
    worst, mism = 0, 0
    for label, x in samples:
        ref = w2 @ np.maximum(w1 @ x + b1, 0.0) + b2
        got = fwd(qw1, b1, qw2, b2, x)
        diff = int(np.max(np.abs(ref-got))*1e6); worst = max(worst, diff)
        mism += int(np.argmax(ref) != np.argmax(got))
    print(f"per-vector activation scale: worst={worst} ({worst/1e6:.6f}) argmax mismatches={mism}/{len(samples)}")


if __name__ == "__main__": main()
