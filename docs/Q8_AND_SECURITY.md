# INT8 Q8_0 Dispatch + Security Hardening — Implementation Pass 2

> **Pass 3 update (2026-11-30):** pass 3 cached the Q8 quantised weights once per
> immutable model, so the on-the-fly-quantisation cost below is now paid once at
> load. Measured after caching: Q8 host p50 **74,391 ns** (was 1,013,868 ns,
> ~13.6× faster; now ~5× slower than scalar instead of ~66×), and under QEMU TCG
> **3.37 M cycles** (was 20.35 M, ~1.19× scalar instead of ~9×). Accuracy is
> unchanged (491/500, 0/500 argmax mismatches, calibration diff 32,407). Pass 3
> also added an exhaustive 8-group edge-case C suite (`tests/test_edge_cases.c`),
> a 12-case QEMU shell edge harness (`tools/shell_edge.py`), non-finite weight
> validation, JSON brand escaping, null-pointer guards, robust QEMU wrappers,
> and a corrected report gate note. All wired into `make test`/`make selftest`.

*Everything below was implemented, compiled, booted, and measured. No claims are aspirational.*

---

## 1. Summary

This pass added a fourth kernel to the AEGIS-X measured-dispatch registry and hardened two real security issues found by static analysis:

1. **New `q8` kernel** — INT8 Q8_0 weight quantization (per-32-block scales), wired into the registry, gates, build system, host benchmark, CSV, dashboard, and report generator.
2. **Evidence-driven design** — five Python design studies established empirically which quantization scheme preserves predictions before any C was written.
3. **Security fix: gate bypass** — `ai_output_diff()` used an unchecked float→uint32 cast; a large or NaN disagreement could wrap to a small value and **bypass the correctness gate**. Now saturates to `UINT32_MAX`.
4. **Security fix: download scheme** — `download_tinystories.py` accepted arbitrary URL schemes (bandit B310 MEDIUM). Now HTTPS-only with redirect re-check and optional pinned SHA-256 verification.
5. **Security regression tests** — 3 new deterministic tests prove the fixes, wired into `make test` and CI.

---

## 2. The design decision: why weights-only Q8_0

Before writing the kernel, five design studies measured candidate schemes against the real trained model (491/500, seed 7):

| Scheme | Worst scaled diff | Argmax mismatches |
|---|---|---|
| Q8_0 weights **and** activations, per-32 block | 21,399,706 | **422 / 500** |
| Q8_0 weights + activations, per-vector scale | 21,400,028 | **379 / 500** |
| **Q8_0 weights only, per-32 block (chosen)** | **69,403** | **0 / 500** |
| Q8_0 weights only, block=8 | 57,071 | 0 / 500 |
| Q8_0 weights only, block=64 | 77,965 | 1 / 500 |

**Conclusion:** quantizing activations destroys predictions (the input vector is where small differences become decisions). Weight-only Q8_0 is prediction-preserving. Block size 32 (matching llama.cpp's Q8_0 layout) is a good tradeoff.

The kernel therefore:
- quantizes `float32` weights into per-32-block `int8` codes + float scales on the fly (same `model.bin` for every kernel — no new artifact),
- keeps activations `float32` (inner product is `float code × float activation`),
- uses a dedicated gate `AI_KERNEL_Q8_GATE_DIFF = 200000` (~3× the measured worst diff 69,403, so a prediction-changing model is still banned).

Measured Python (design study) vs implemented C (host test): 32,411 vs 32,407 calibration diff — agreement to 4 units confirms the C matches the study.

---

## 3. Registry integration

- `include/ai.h`: new `AI_KERNEL_Q8` enum entry, `ai_forward_q8()` declaration, `AI_Q8_BLOCK` and `AI_KERNEL_Q8_GATE_DIFF` constants.
- `src/ai.c`: name `"q8"`, registry case, eligibility (always eligible, like scalar — portable C, no ISA requirements), and per-kernel gate selection in `ai_dispatch()`.
- `Makefile`: `kernels-q8.o` in both unikernel and host engine object lists, compiled with `-mno-avx`; `--kernel q8` added to `dispatch-csv`.
- `src/host_bench.c`: `--kernel q8` parsing, usage text, and a `dispatch_cycles_q8` CSV column.
- `tests/test_dispatch.c`: Q8 equivalence check with the dedicated gate; all `check_kernel` calls now take an explicit diff limit.
- `dashboard/app.js` and `tools/make_report.py`: added `"q8"` to the kernel order so the dashboard/report show it.

---

## 4. Measured results

### Host equivalence (`make test`)
```
scalar   worst diff        0 / 500  argmax mismatches 0 / 500
avx2     worst diff        9 / 500  argmax mismatches 0 / 500
fma      worst diff        7 / 500  argmax mismatches 0 / 500
q8       worst diff    69405 / 200000  argmax mismatches 0 / 500
dispatch equivalence passed
```

### Boot dispatch evidence (QEMU TCG, `build/unikernel.log`)
```
dispatch_kernel=scalar
dispatch_eligible_mask=9      # scalar + q8
dispatch_measured_mask=9
dispatch_banned_mask=0
dispatch_cycles_scalar=2297386
dispatch_cycles_q8=20352440
dispatch_diff_q8=32407
```
Q8 passed the gate (diff 32,407 < 200,000) but was ~8.9× slower under TCG when
quantization ran on every inference; the pass-3 cache reduced this to ~1.19×.
**The measured dispatcher correctly kept scalar** — exactly the behavior the
project's methodology promises.

### Host factorial CSV (`make dispatch-csv`)
```
variant,kernel,...,correct,...,dispatch_cycles_q8,...
linux-host,scalar,1,...,491,...
linux-host,avx2,1,...,491,...
linux-host,fma,1,...,491,...
linux-host,q8,1,...,491,...   # same accuracy; ~66x slower on-the-fly, ~5x after pass-3 cache
```
Q8 scores **491/500 — identical to scalar** — confirming quantization introduced zero prediction changes on the full frozen set.

### Full gate (`make selftest`)
`SELFTEST EXIT: 0` — all C suites, 13 Python tests, 3 security regressions, 6 shell-smoke checks, benchmark (491/500, 98.20%), dispatch CSV, and probe (`-cpu max`: AVX2 ratio 3.25×, FMA ratio 10.87×/20.57× slower than scalar) all pass.

---

## 5. Security audit

### Tooling
- GCC `-fanalyzer` on `ai.c`, `kernels_q8.c`, `host_caps.c`: **0 findings**.
- `bandit` on `tools/` and `scripts/`: MEDIUM finding resolved; remaining LOW findings are justified (deterministic fixture RNG, asserts in design studies, subprocess with fixed arguments).
- Manual boundary review: shell line buffer, `parse_uint32` overflow, model/sample validation, CSV/JSON writing, dashboard DOM construction (all use `textContent`, no `innerHTML`).

### Finding 1 (real): correctness-gate bypass via float→uint32 cast — FIXED
`ai_output_diff()` computed `(uint32_t)(worst * AI_DIFF_SCALE)`. For a candidate whose disagreement exceeded `UINT32_MAX / AI_DIFF_SCALE` (≈4.29 logits), the C conversion is **undefined behavior** and on x86 (`cvttss2si`) wraps to a small value, which could make a **wrong kernel pass the gate**. A NaN delta converted to 0 was even worse. Fixed by saturating both cases to `UINT32_MAX`, so any out-of-range candidate is always banned.

### Finding 2 (real): unrestricted URL scheme in model downloader — FIXED
`download_tinystories.py` passed user-supplied URLs straight to `urlopen`, allowing `file:`/`data:` schemes (bandit B310 MEDIUM). Fixed with an HTTPS-only allowlist, a redirect scheme re-check, and optional `--model-sha256` / `--tokenizer-sha256` pins verified before the temp file is promoted (was only recording hashes, not verifying them).

### Regression tests (`tests/test_security.py`, in `make test`)
```
PASS  gate saturates huge/NaN diffs to UINT32_MAX (no bypass)
PASS  file:/ URL rejected before any I/O
PASS  malformed SHA-256 pin rejected before download
```

---

## 6. Honest limitations

- Q8 is a **weight-only** INT8 scheme with float activations — not the pure INT8×INT8 AVX2 kernel that `llm.asm` uses. A true integer dot product would need a pre-quantized activation path and was rejected by measurement here (379–422/500 prediction changes).
- Q8 quantises weights **once per immutable model** (pass-3 cache) and reuses the int8 codes; it is still slower than scalar (~5× host, ~1.19× TCG) because dequantised-weight dot products replace plain float32 ones, but it no longer pays the quantisation cost on every pass. Its value is (a) proving the prediction-preserving property with an independent implementation and (b) establishing the registry/gate machinery for a future pre-quantized package where the codes are packed in the artifact.
- No pre-quantized model artifact was added; all kernels still read the same `model.bin`.
- No SMP, BPE tokenizer, or PyTorch Transformer parity work was done in this pass.

---

## 7. Files changed

**Source:** `src/kernels_q8.c` (new), `src/ai.c`, `src/host_bench.c`, `include/ai.h`
**Build:** `Makefile`
**Tests:** `tests/test_dispatch.c`, `tests/test_security.py` (new)
**Tooling:** `tools/download_tinystories.py`, `tools/make_report.py`, `dashboard/app.js`
**Design studies (evidence, not shipped runtime):** `tools/q8_design_study.py`, `tools/q8_variants.py`, `tools/q8_int_study.py`, `tools/q8_activation_study.py`, `tools/q8_block_study.py`, `tools/q8_confirm.py`
**Generated:** `dashboard/data/results.json`, `results.js`, `build/dispatch.csv`
