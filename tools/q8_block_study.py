#!/usr/bin/env python3
"""Find a Q8_0 block size that preserves predictions, and measure margins.

Reports, for block sizes 8/16/32/64/128 and per-row scaling:
  - worst scaled logit diff vs float32 inference
  - argmax agreement over all frozen samples
  - minimum top1-top2 logit margin (how close the model is to a tie)
This is the evidence used to set a dedicated quantization correctness gate.
"""

import struct, sys
from pathlib import Path
import numpy as np

INPUTS, HIDDEN, OUTPUTS = 784, 128, 10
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


def quantise(mat, block):
    rows, n = mat.shape; nb = (n+block-1)//block
    scales = np.zeros((rows, nb), dtype=np.float32); codes = np.zeros((rows, n), dtype=np.int16)
    for r in range(rows):
        for b in range(nb):
            s, e = b*block, min(b*block+block, n); amax = float(np.max(np.abs(mat[r, s:e])))
            if amax == 0.0: continue
            sc = np.float32(amax/127.0); scales[r, b] = sc
            codes[r, s:e] = np.clip(np.round(mat[r, s:e]/sc), -127, 127).astype(np.int16)
    return scales, codes


def dequant(scales, codes, n, block):
    rows = codes.shape[0]; out = np.empty((rows, n), dtype=np.float32)
    for r in range(rows):
        for b in range(0, n, block):
            e = min(b+block, n); idx = b//block
            out[r, b:e] = scales[r, idx] * codes[r, b:e]
    return out


def evaluate(block, w1, b1, w2, b2, samples):
    qw1 = dequant(*quantise(w1, block), INPUTS, block)
    qw2 = dequant(*quantise(w2, block), HIDDEN, block)
    worst, mism, min_margin = 0, 0, float("inf")
    for label, x in samples:
        ref = w2 @ np.maximum(w1 @ x + b1, 0.0) + b2
        got = qw2 @ np.maximum(qw1 @ x + b1, 0.0) + b2
        worst = max(worst, int(np.max(np.abs(ref-got))*1e6))
        mism += int(np.argmax(ref) != np.argmax(got))
        s = np.sort(ref); min_margin = min(min_margin, float(s[-1]-s[-2]))
    return worst, mism, min_margin


def main():
    w1, b1, w2, b2 = load_model(MODEL); samples = load_samples(SAMPLES)
    print(f"model={MODEL} samples={len(samples)}")
    print(f"{'scheme':28s} {'worst_scaled':>12s} {'mismatches':>12s} {'min_margin':>12s}")
    for block in (8, 16, 32, 64, 128):
        worst, mism, margin = evaluate(block, w1, b1, w2, b2, samples)
        print(f"Q8_0 block={block:<3d}            {worst:>12d} {mism:>10d}/{len(samples)} {margin:>12.5f}")


if __name__ == "__main__": main()
