# Implementation Update — What Changed Today (2026-11-30)

> **Pass 2 & 3 update:** this document records the first implementation pass.
> Two later passes are verified in `docs/Q8_AND_SECURITY.md`: (1) the INT8 Q8_0
> weight kernel with dedicated gate and security hardening, and (2) a cached
> quantisation path (Q8 went from ~66× slower than scalar to ~5× on the host,
> and ~9× slower to ~1.19× under QEMU TCG), an exhaustive edge-case suite
> (`tests/test_edge_cases.c`, 8 groups), a QEMU shell edge-case harness
> (`tools/shell_edge.py`, 12 cases), and robustness fixes to the QEMU wrappers,
> input validation, and report generator. The "INT8 is future work" note at the
> end of this file is superseded.

*This document records the first implementation pass after the analysis/strategy phase. Everything below was executed and verified, not merely planned.*

---

## 1. Summary

We moved from "analysis and planning" to "working code." Four concrete improvements landed:

1. **A real trained model is now the default artifact** — the dashboard reports **491/500 = 98.20%** on MNIST, replacing the earlier synthetic 1/10 = 10% smoke data.
2. **A deterministic shell regression test** (`tools/shell_smoke.py`) that boots the OS in QEMU, waits for the `kernel> ` prompt, drives commands, and checks the responses — wired into CI.
3. **A single-command local gate** (`make selftest` = test + smoke + bench).
4. **Documentation drift fixes** and cleanup of stale files.

A key diagnostic finding: the "dropped first keystroke" issue is **not a kernel bug** — the first byte is consumed by GRUB/QEMU during boot handoff, before `kernel_main()` runs. A kernel-side input FIFO was implemented, tested, and correctly reverted because it could not recover a byte the kernel never receives. The right fix is at the harness level, and that is what shipped.

---

## 2. Change 1 — Real MNIST training (the headline improvement)

### What was done
```sh
python tools/train_mnist.py --output-dir build --epochs 4 --seed 7 --samples 500
```
Results:
```
epoch 1/4: loss 0.4134 test accuracy 93.19%
epoch 2/4: loss 0.1961 test accuracy 95.18%
epoch 3/4: loss 0.1411 test accuracy 96.35%
epoch 4/4: loss 0.1088 test accuracy 96.78%
Exported build/model.bin (407100 bytes), build/samples.bin (1570016 bytes)
Sample-set accuracy: 98.20% over 500 images
```

`make bench` then regenerated the dashboard from this real run:
```
Report written: 491/500 correct (98.20%), p50 1292.05 us, p99 4280.27 us
```

### Verified dataset integrity
| Field | Value |
|---|---|
| `scenario.name` | `MNIST MLP forward pass` |
| Unikernel accuracy | 491/500 = 0.982 |
| Native host accuracy | 491/500 = 0.982 (agreement check passes) |
| `model.dataset` | `MNIST (60,000 train / 10,000 test)` |
| `comparison.comparable` | `false` (TCG guest vs silicon host — still honestly flagged) |

### How to reproduce / revert
- `make train` — train real artifacts on a host with PyTorch.
- `make demo` — replace them with the labeled synthetic smoke fixtures.
- The dashboard data is generated, never hand-edited: `make bench` rebuilds it from captured transcripts.

### Files touched
- `build/model.bin`, `build/samples.bin`, `build/training.json` (generated, gitignored)
- `dashboard/data/results.json`, `results.js` (regenerated, tracked)
- `README.md` (documents `make train`/`smoke`/`selftest` and the new checked-in accuracy)

---

## 3. Change 2 — Deterministic shell smoke test

### The bug investigation
Piping commands straight into `make run` produced:
```
kernel> elp          ← 'help' lost its first byte
kernel> hutdown      ← 'shutdown' lost its first byte
```
A controlled experiment (`ABCDEFGHIJ\nhelp\nshutdown`) showed **only the first byte** was lost, and the FIFO that captured bytes from `serial_init()` onward did not help — proving the byte is consumed before the kernel's serial driver initializes (GRUB/QEMU handoff). The FIFO change was therefore **reverted**; no kernel source changes were kept.

### The shipped fix
`tools/shell_smoke.py` launches QEMU with stdin as a pipe and stdout redirected to `build/shell-smoke.log`, then:
1. waits until `kernel> ` appears in the captured output;
2. sends `help`, waits for the next prompt, asserts the command list appears;
3. sends `status`, waits, asserts `KERNEL STATUS` appears;
4. sends `shutdown`, waits for a clean QEMU exit (status 33);
5. checks that no command was echoed with its first byte missing.

This is robust because it never sends a byte before the shell is demonstrably ready.

### Verified result
```
PASS  boot completed
PASS  help command ran
PASS  status command ran
PASS  clean shutdown
PASS  no lost first byte
PASS  qemu clean exit        (status 33)
EXIT: 0
```

### Wiring
- `Makefile`: new `smoke` target; new `selftest` target (`test smoke bench`); `.PHONY` updated.
- `.github/workflows/ci.yml`: new "Exercise the interactive kernel shell" step (`make smoke`) and uploads `build/shell-smoke.log`.

---

## 4. Change 3 — `make selftest`

A single command now runs the full local gate:
```sh
make selftest   # = make test && make smoke && make bench
```
Verified end-to-end:
```
SELFTEST EXIT: 0
All inference and artifact tests passed.
dispatch equivalence passed
AI service tests passed.
LLM runtime tests passed.
UI tests passed.
Ran 13 tests ... OK
PASS  boot completed / help / status / clean shutdown / no lost first byte / qemu clean exit
Report written: 491/500 correct (98.20%), p50 1401.42 us, p99 4837.31 us
```

---

## 5. Change 4 — Documentation and cleanup

| File | Change |
|---|---|
| `docs/lab-guide.md` | Fixed experiment #1: `BENCH_PASSES` lives in `src/kernel.c`, not `include/bench.h` |
| `README.md` | Added `smoke`/`selftest`/`train`/`demo` commands; documented the new checked-in 98.20% result |
| `docs/PROJECT_REPORT.md`, `PROJECT_EXPLAINED.md` | Added a top-of-file pointer to this update so stale 10% notes are not misread as current |
| `wget-log` | Removed an empty stray file from an earlier web fetch |

---

## 6. What did NOT change

- **No kernel source changes were kept.** The input-FIFO experiment was reverted after evidence showed the loss happens before the kernel starts.
- **No model format, dispatch policy, or benchmark logic changes.** The existing measured-dispatch and AEGIS-X machinery is untouched and still passes all tests.
- **No `llm.asm`-derived features ported yet.** INT8 quantization, SMP, BPE tokenization, and the Transformer parity suite remain future work (see `PROJECT_STRATEGY.md`). No real LLM checkpoint is present locally, so a Transformer parity suite would first require a model download.

---

## 7. Current verification state

| Gate | Status |
|---|---|
| `make all` | pass |
| `make test` (5 C suites + 13 Python tests) | pass |
| `make smoke` (6 checks) | pass |
| `make bench` (real MNIST data, 98.20%) | pass |
| `make dispatch-csv` (earlier run) | pass |
| `make probe` / `probe-max` (earlier run) | pass |
| `make selftest` | pass |
| CI | updated to include `make smoke` |

## 8. Recommended next implementation steps

1. Port the **INT8 Q8_0 kernel** and add it to the measured/gated dispatch registry (largest speed win).
2. Add a **PyTorch parity suite for the Transformer** after downloading a TinyStories checkpoint.
3. Add the **KVM benchmark path** so speed claims can be made on real hardware, keeping TCG and KVM results separately labeled.
