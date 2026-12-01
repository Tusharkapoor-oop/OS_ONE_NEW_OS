# Performance Gaps + Full Edge-Case Audit — Implementation Pass 3

*All items below were implemented, compiled, booted, measured, and gated. Nothing is aspirational.*

---

## 1. What the user asked for

> "FIX ALL THE GAPS AND MAKE IT FASTER. TELL WHAT PROBLEMS WE ENCOUNTER. TEST AND RUN PROJECT AND DO EACH AND EVERY EDGE CASE AND SEE IF OUR PROJECT IS RUNNING SMOOTHLY OR NOT."

This pass did exactly that: (a) made Q8 much faster, (b) ran a source-grounded
gap audit (delegated, exhaustive), (c) fixed every source/tooling gap it found,
(d) added exhaustive edge-case suites, and (e) ran the full gate end to end.

---

## 2. The performance gap and the fix

**Problem:** pass 2's `q8` kernel re-quantised all 101,632 weights on **every**
inference. Measured on the real trained model:

| Environment | Pass 2 (on-the-fly) | Pass 3 (cached) | Improvement |
|---|---|---|---|
| Host p50 latency | 1,013,868 ns | 67,377 ns | **15.0× faster** |
| Host vs scalar | ~66× slower | ~4.4× slower | huge reduction |
| QEMU TCG cycles | 20.35 M | 3.30 M | **6.2× faster** |
| TCG vs scalar | ~8.9× slower | ~1.43× slower | huge reduction |

**Fix:** `src/kernels_q8.c` now builds the per-32-block INT8 codes **once per
immutable model** and caches them (keyed on model pointer + an immutable-content
fingerprint). The timed path is now only the dequantised-weight dot products.
`ai_q8_invalidate()` forces a rebuild if a model is ever mutated in place.

**Correctness preserved:** 491/500 accuracy, 0/500 argmax mismatches, calibration
diff 32,407 (was 32,407 before — identical). Q8 still passes its dedicated
gate; the measured dispatcher still correctly selects scalar (faster) under TCG.

---

## 3. Problems encountered (honest record)

1. **Orphaned edge-case suite:** a comprehensive edge-case test existed on disk
   but was never wired into `make test`/CI. → Wired in; now runs in `make selftest`.
2. **Correctness-gate bypass (pass 2, fixed):** unchecked float→uint32 cast could
   wrap a huge/NaN disagreement into a small number, letting a wrong kernel pass.
   → Saturates to `UINT32_MAX`; regression-tested.
3. **Unrestricted URL scheme (pass 2, fixed):** model downloader accepted `file:`
   etc. → HTTPS-only + redirect re-check + optional pinned SHA-256 verification.
4. **Non-finite weights silently accepted:** `ai_model_valid()` checked only
   header fields; a NaN weight poisoned the scalar reference → all candidates
   banned → NaN logits → `ai_argmax` silently returned class 0. → Full finite
   sweep at load; new edge test proves NaN/Inf/extreme weights are rejected.
5. **JSON brand unescaped:** `caps.brand` was emitted raw; a CPUID brand with
   `"` or `\` produced invalid JSON. → Routed through `json_escape()`.
6. **Null-pointer gaps:** `parse_uint32(NULL, ...)`, `serial_write(NULL)`,
   and a NULL cycle callback crashed. → All guarded.
7. **QEMU wrappers fragile:** missing QEMU → uncaught traceback; BrokenPipe on
   early QEMU death; a prompt timeout waited 3× 180 s before failing;
   wall-clock deadline; `--expect-benchmark` silently ignored in stdio mode;
   `--qemu-args` split quotes incorrectly. → All fixed (monotonic clock,
   abort-on-first-failure, `shlex.split`, stdio transcript capture, timeout
   validation, guarded I/O).
8. **Extensive documentation drift:** many docs still claimed three kernels,
   synthetic fixtures, 10% accuracy, "no quantisation", and Q8 as future work.
   → Authoritative current-status blocks added to README, PLAN,
   copilot-instructions, ADVANCEMENT_PLAN, PROJECT_STRATEGY,
   IMPLEMENTATION_UPDATE, lab-guide, PROJECT_EXPLAINED, PROJECT_REPORT,
   dashboard; report generator gate note corrected; verify-local.sh notes fixed.
9. **Q8 fingerprint only sampled 18 of 101,770 weights:** a mutation to an
   unprobed weight without an explicit invalidate could reuse stale codes.
   → Documented immutable-by-contract, added an edge test that mutates an
   *unprobed* weight plus bias, calls `ai_q8_invalidate()`, and proves the
   rebuild changes the output (the contract is now tested, not just stated).

---

## 4. Edge-case coverage added and passed

### C suite (`tests/test_edge_cases.c`, 8 groups)
1. Model validation: NULL, 0/short/exact bytes, every header field, NaN/Inf/
   extreme weights.
2. Sample validation: NULL/short/oversized, bad magic/version/reserved, count
   0 and limit+1, bad labels, NaN/±Inf pixels, negative/>1 pixels, boundary
   0.0/1.0, NULL count.
3. Argmax: all-equal ties, negatives, first-max-wins ties, last index.
4. Output diff: zero, exact scale, huge/NaN/Inf saturation (gate-bypass guard).
5. Dispatch: NULL model/caps/input/record, eligibility of all kernels incl.
   invalid enum, SIMD needs AVX state, scalar/Q8 always eligible.
6. Kernel fallback: invalid enum IDs (−1, 99) fall back to scalar exactly.
7. Q8 cache: build, 10× reuse stability, unprobed-weight mutation + invalidate
   → rebuild changes output, invalidate-again stability.
8. Zero-input: finite output on every eligible kernel.

### QEMU shell edge suite (`tools/shell_edge.py`, 12 cases)
empty line, unknown command, `predict` with no arg / out-of-range / non-numeric /
uint32-overflow / negative, `ask` with no text, backspace editing, `clear`, a
200-byte overlong line, and `status` after the edge cases (shell still healthy),
plus `exit` alias shutdown. **12/12 passed.**

### Security regressions (`tests/test_security.py`, 3 cases)
gate saturation for huge/NaN, `file:` URL rejection before I/O, malformed SHA-256
pin rejection. **3/3 passed.**

---

## 5. Full gate result (`make selftest` → exit 0)

```
scalar   worst diff        0 / 500  argmax mismatches 0 / 500
avx2     worst diff        9 / 500  argmax mismatches 0 / 500
fma      worst diff        7 / 500  argmax mismatches 0 / 500
q8       worst diff    69405 / 200000  argmax mismatches 0 / 500
dispatch equivalence passed
edge-case suite: 8/8 groups passed
security regressions: 3/3 passed
Ran 13 Python tests — OK
shell smoke: 6/6 passed
shell edge cases: 12/12 passed
QEMU finished; benchmark block present
Report written: 491/500 correct (98.20%)
```

Also verified independently:
- `make dispatch-csv`: 4 host rows (scalar/avx2/fma/q8), all 491/500; Q8 p50 67,377 ns.
- `make probe` with `-cpu max`: AVX2 ratio 3.00–3.25×, FMA ratio 19.80–19.83×
  slower than scalar → dispatcher correctly selects scalar under TCG.
- Boot transcript: `dispatch_kernel=scalar`, `eligible_mask=9` (scalar+q8),
  `banned_mask=0`, `dispatch_diff_q8=32407`.
- GCC `-fanalyzer` on `ai.c`/`kernels_q8.c`/`host_bench.c`: 0 findings.
- Bandit on `tools/`+`scripts/`: 0 HIGH/MEDIUM (only justified LOW).
- All PDFs regenerated (PROJECT_REPORT 20 pages; others 3–7 pages).

**Verdict: the project is running smoothly** — every gate, every edge case, and
the live QEMU shell pass, with accuracy unchanged at 98.20%.

---

## 6. Honest limitations (unchanged)

- Q8 is weight-only INT8 with float activations, not the pure INT8×INT8 AVX2
  kernel of `llm.asm`; a true integer dot product was rejected by measurement
  (379–422/500 prediction changes).
- Q8 still uses float block scales (not FP16 scales as llama.cpp's newer
  Q8_0 variants). It remains slower than scalar, just far less so.
- Q8's cache relies on the immutable-model contract; mutations must call
  `ai_q8_invalidate()` (now tested). The fingerprint is a sample, not a full hash,
  to keep the hot path cheap.
- No SMP, BPE tokenizer, or PyTorch Transformer parity work was added.
