# What We Have Built So Far — And How To Make It Much More Powerful

*Status report and advancement plan, written after a full end-to-end run of the project on 2026-11-30.*
*Reference comparison: [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (4.0k stars, 612 forks).*

> **AUTHORITATIVE CURRENT STATUS (2026-11-30, pass 3):** this was a point-in-time
> plan. Since it was written, the checked-in artifacts became **real MNIST**
> (491/500 = 98.20%), a fourth INT8 Q8_0 weight kernel (`q8`) shipped with a
> dedicated 200000-unit gate and a cached quantisation path, `make smoke` /
> `make selftest` landed, and two security fixes (correctness-gate overflow
> bypass + HTTPS-only downloader) were applied. `docs/PROJECT_STRATEGY.md`
> supersedes the "future work" items below; `docs/Q8_AND_SECURITY.md` has the
> measured evidence.

---

# PART 1 — What we have actually done (verified today, not claimed)

> **Local status addendum (2026-11-30, after the first implementation pass):**
> no commit, push, pull request, or other GitHub mutation was made. The current
> local artifacts are real MNIST artifacts, not the synthetic fixtures described
> below: host-side evaluation is **96.78% over 10,000 MNIST test images**, and
> both native and kernel tests classify **491/500 (98.20%)** of the frozen
> 500-image sample set correctly. `make test smoke` was rerun locally: all five
> C suites, 13 Python tests, and all six QEMU serial-shell checks pass. The new
> `tools/shell_smoke.py` waits for the real shell prompt before sending input;
> the earlier piped-byte race is a harness issue, not a retained kernel fix.
> See `IMPLEMENTATION_UPDATE.md` for the implementation evidence.
>
> **The advanced-LLM milestone is not complete.** Source inspection confirms
> that TinyStories uses longest-match tokenization instead of reference BPE and
> its RoPE frequency calculation is not reference-compatible; synthetic runtime
> tests do not establish pretrained-model correctness. The native framebuffer
> renderer clears history on scroll, maps lowercase to uppercase, lacks normal
> punctuation and extended editing, and ignores `llm_generate()` errors. Real
> TinyStories token/logit/greedy-token parity and console integration tests are
> therefore prerequisites before Q8, SMP, Qwen3, or persistent KV chat. None of
> those advanced capabilities is implemented in this repository yet.

## Historical first end-to-end audit

The remaining sections in Parts 1–4 record the earlier audit and roadmap. They
are retained as historical evidence, not as a claim that their old fixture data
or unresolved-input findings still describe the current working tree. Everything below was **executed**, not inferred. Docker Desktop was started, the toolchain image was built, and the four authoritative CI steps plus the live OS were run.

## 1.1 The machine we built

A **freestanding x86-64 unikernel**: GRUB boots it through Multiboot2; the assembly stub enters 64-bit long mode; everything then runs in **ring 0, single address space, with no libc, no scheduler, no syscalls, and no filesystem**. Model weights arrive as GRUB modules and are consumed zero-copy.

Two AI workloads live inside it:
- a **784→128→10 MLP** (digit recognizer) — the benchmark workhorse;
- a **llama2.c-style TinyStories Transformer** (RMSNorm, RoPE, grouped-query attention, SwiGLU, KV cache, greedy decoding) with a **framebuffer console + PS/2 keyboard** — on a separate ISO.

Plus a small 42-token character RNN behind the `ask TEXT` command.

## 1.2 The build succeeded

| Artifact | Size |
|---|---:|
| `build/kernel.elf` | 76,680 B |
| `build/ai-os-lab.iso` | 5,709,824 B |
| `build/host-bench` (native Linux baseline) | 35,376 B |
| `ai-os-lab:toolchain` Docker image | 743 MB |

The build uses strict `-Wall -Wextra -Werror -std=c11 -ffreestanding`, and compiles the three math kernels in **separate translation units with different ISA flags** (`-mno-avx`, `-mavx2`, `-mavx2 -mfma`).

## 1.3 All tests passed

```
build/test-ai          model 407100 B, samples 10 x 3140 B, all inference/artifact tests passed
build/test-dispatch    avx=1 avx2=1 fma=1 state=1
                       scalar/avx2/fma: worst diff 0/500, argmax mismatches 0/10
build/test-ai-service  AI service tests passed
build/test-llm-runtime LLM runtime tests passed
build/test-ui          UI tests passed
python3 -m unittest discover: Ran 13 tests — OK
```

Meaning: on this host all three kernels are numerically equivalent to scalar and all API contracts hold.

## 1.4 The benchmark ran end-to-end

`make bench` built the dashboard ISO, booted it in QEMU (26.8 s), confirmed the `@@BENCH` block, ran the native baseline, and regenerated `dashboard/data/results.{json,js}`:

```
Report written: 1/10 correct (10.00%), p50 1708.15 us, p99 4310.01 us
```

**Important:** that accuracy is 10% because the checked-in artifacts are **synthetic smoke fixtures with untrained weights**. It is not a measure of model quality — it proves the plumbing works. A real `make train` run is documented at ~98%.

## 1.5 The factorial dispatch experiment ran

`make dispatch-csv` forced each kernel on the native side (10,000 passes each), producing real CSV cells:

| Kernel forced | p50 | throughput |
|---|---:|---:|
| scalar | 26,990 ns | 33,040 /s |
| avx2 | 12,325 ns | 71,131 /s |
| fma | 13,302 ns | 62,405 /s |

This is the "separate environment effect from kernel effect" experiment — the core scientific contribution.

## 1.6 The probe reproduced the headline finding — live

Default CPU (`probe`): QEMU advertises no AVX (`avx=0 avx2=0 fma=0`), scalar layer-1 = 3,187,564 cycles.

`-cpu max` (`probe-max`): CPUID suddenly advertises everything:

```
avx=1 avx2=1 fma=1  cr4_after=0x40620  osxsave_now=1  xcr0=0x7
layer1 scalar cycles=3148411
-- avx2 kernel executing --
  maxdiff_scalar_avx2_scaled=0.000015
  layer1 avx2 ratio=3.25   layer2 avx2 ratio=3.38
-- avx2+fma kernel executing --
  maxdiff_scalar_fma_scaled=0.000015
  layer1 fma ratio=20.64   layer2 fma ratio=23.65
```

**This is the project's whole thesis in one log:** CPUID says "use AVX2," but under emulation AVX2 is ~3.3× **slower** and FMA ~21–24× **slower** than scalar, while producing the same answer. That is exactly why the kernel times kernels and gates them on correctness instead of trusting CPUID. This is genuinely novel for a teaching/demo OS project and is our strongest differentiator.

## 1.7 The AI OS itself booted and accepted commands

```
[1/8] Serial console (COM1, 115200 8N1) .................. READY
[2/8] IDT: 32 CPU exception gates ....................... READY
[3/8] Physical frame allocator (4 KiB bitmap) ........... READY
[4/8] Paging: 1 GiB identity map, 2 MiB pages ........... READY
[5/8] GRUB modules (initrd, no filesystem) .............. READY
[6/8] TSC calibration (PIT channel 2, 50 ms) ............ READY
[7/8] CPU features (CPUID snapshot) ..................... READY
      DISPATCH (measured, not assumed): selected = scalar
[8/8] Execution kernel selected by measurement .......... READY

Accuracy 1/10 (10%) | p50 1794.47 us | p99 4090.27 us
Throughput 519 inferences/s | Total resident 2909 KiB
```

Shell session worked: `status` reported footprint/heap/free frames; `predict 0` and `predict 3` printed all ten logits (both predicted 9 — expected with untrained weights); `ask hello` streamed `ready from ring zero`; `shutdown` exited cleanly through QEMU's debug-exit port.

## 1.8 One real bug found during the run

When commands were piped in immediately, the **first keystroke was consumed**: `help` arrived as `elp`, `shutdown` as `hutdown`. This is a genuine input-readiness race — characters sent before the keyboard/serial path is fully armed are dropped. It only affects scripted instant input (a human typing after the shell prompt is fine), but it is a real finding and is now at the top of the fix list (§3.1).

## 1.9 What we have *not* yet done (honest inventory)

| Capability | Status |
|---|---|
| Model quality | checked-in data is untrained/smoke; real training works but is not the default artifact |
| Quantization | none — everything is float32 |
| LLM size | TinyStories-260K, not a modern multi-billion-param model |
| Tokenizer | greedy longest-match, not true BPE merge ranks |
| Sampling | greedy argmax only (no temperature / top-p / top-k) |
| Parallelism | single CPU; no SMP/APIC, no multi-threaded decode |
| Training | offline PyTorch only; no on-target trainer |
| Verification | equivalence vs scalar, but no PyTorch parity suite for the Transformer |
| Virtualization / in-kernel security | none (no ring -1, no eBPF) |
| Kernel size / boot speed | ~76 KB ELF, 5.7 MB ISO; boot→first inference ~150 ms |

---

# PART 2 — What `llm.asm` is, and the honest gap

`alesha-pro/llm.asm` is a 4,000-star project with the slogan *"AI where it doesn't belong"*. It is **100% pure x86-64 NASM assembly — zero C, zero libc, zero dependencies**, organized in five phases:

| Phase | What it does | Size | Headline result |
|---|---|---:|---|
| 01 | Qwen3-0.6B static ELF inference | 15.1 KB | 126.8 tok/s (40 threads), **+18–36% vs llama.cpp**, 64/64 PyTorch parity |
| 02 | Bootable bare-metal OS | 25.4 KB | 74–94 ms boot, 134.9 tok/s on KVM (16 vCPU), runs on Proxmox with **0 GB disk** |
| 03 | Mini-GPT trainer + 80×24 Braille TUI | 33.9 KB | 27,662 tok/s, gradient cosine **1.0000000000** vs PyTorch |
| 04 | Ring `-1` SVM hypervisor / live kernel patcher | 75.4 KB | 97.54% pass@1 on kernel-crash repair |
| 05 | Linux 6.12 eBPF LSM with INT8 RNN | 21.3 KB | 5.65 µs median hook, 0 floats, 500/500 parity |

Its technical edge comes from: **INT8×INT8 AVX2+F16C kernels** (`vpmaddubsw`/`vpmaddwd` with FP16 block scales), head-major contiguous KV cache, parallel GQA, 2 MiB huge-page identity mapping, hand-written assembly, and hard numerical parity tests.

## The gap in one sentence

**They optimized for extreme minimalism, raw speed, and breadth of "AI in forbidden places"; we optimized for measurement integrity, honest simulation, and a clean teaching architecture.** Their Qwen3 runs at ~127 tok/s on 40 threads and fits in 15 KB; our largest model is 260K params in ~76 KB of C kernel. We are smaller in ambition today, but we have something they do not: a **repeatable, correctness-gated, factorial measurement methodology** that proves *why* a dispatch decision was made. The smart upgrade is not to copy them — it is to **combine their performance techniques with our measurement discipline**.

---

# PART 3 — How to make it more advanced and powerful

Prioritized. Each phase lists concrete changes, why they matter, and the expected payoff.

## Phase A — Fix and clean the foundation (do this first)

1. **Fix the dropped-first-key bug.** Arm the input path before the shell starts, or drain/flush the keyboard buffer when entering `shell_run()`. Add a scripted-input regression test that pipes `help\nshutdown\n` immediately after boot and asserts both commands are recognized.
2. **Ship a real trained artifact by default.** Run `make train`, commit the resulting trained `model.bin`/`samples.bin` (or a separate `build/trained/` set), and make the dashboard show ~98% accuracy. Keep the synthetic fixtures behind an explicit `make demo` label so the smoke test still exists but is never mistaken for a result.
3. **Reconcile documentation drift.** `BENCH_PASSES` actually lives in `src/kernel.c` (not `include/bench.h`); the framebuffer tag in `boot.S` follows the END tag and is likely ignored; README mentions an Intel Core 5 210H while the captured dataset came from an AMD Ryzen 5 5500U. Fix in place.
4. **Add a `make selftest` target** that runs build + all tests + a scripted shell smoke in one command, so a fresh clone proves itself in minutes.

## Phase B — Make inference fast (biggest single win)

5. **INT8 quantization for the MLP and the LLM.** Adopt the `Q8_0`-style scheme: INT8 weights with FP16 block scales and AVX2 `vpmaddubsw`/`vpmaddwd` dot products. Expected: ~4× smaller weights and several-fold faster matvec; turns the 407 KB model into ~100 KB and makes larger models feasible as GRUB modules.
6. **Extend measured dispatch to the Transformer.** Today `llm_runtime.c` uses scalar C loops; the dispatch engine only covers the MLP. Reuse `ai_dispatch()`'s gate/timing machinery for the transformer's `dim×dim`, `dim→hidden`, and GQA matvec shapes so the same "measure, don't assume" policy covers the real workload.
7. **Parallel GQA + contiguous head-major KV cache.** This is the trick that gives `llm.asm` its 16-thread scaling. With SMP (below) it should move us from single-digit tok/s to tens of tok/s.
8. **SMP/APIC boot.** Start application processors from `boot.S`, give each core a stack and a per-core slice of matvec rows, add an IPI-based work queue. The 1 GiB identity map already covers all cores; this is mostly a matter of APIC driver + per-core state. Target: 4–16 vCPU scaling.

## Phase C — Make the model genuinely capable

9. **Package a modern model.** Move from `stories260K` to `Qwen3-0.6B` (or TinyLlama-1.1B) in `Q8_0` form, loaded as a GRUB module. Validate with FNV-1a/SHA-256 just as the current pipeline does.
10. **Real BPE tokenizer.** Replace greedy longest-match with merge-rank BPE so modern model vocabularies tokenize correctly. This is required for step 9 to produce sensible text.
11. **Sampling controls.** Add temperature, top-k, top-p, and repetition penalty behind shell/UI commands; keep greedy as the deterministic default for benchmarks.
12. **Longer context.** Extend the KV cache and RoPE handling from 128 tokens to 512–1024 with a sliding window so prompts are useful.

## Phase D — Systems depth ("more powerful OS")

13. **UEFI + BIOS ISO.** `grub-mkrescue` currently yields BIOS-bootable media; add a GRUB EFI image so the same kernel boots on modern UEFI firmware and on the Proxmox-style 0-disk setup that `llm.asm` demonstrates.
14. **On-target trainer.** Port a from-scratch Mini-GPT training loop (forward + backward + Adam) into the unikernel, with a serial/Braille progress display and checkpoint export as a Multiboot module. This is the single most ambitious item and would match `llm.asm` phase 3 while staying uniquely ours because our dispatch policy would verify each training kernel too.
15. **A safe in-kernel extension mechanism.** A tiny verifier + fixed-slot plugin interface (the spirit of eBPF without the full VM) would let third parties add operators — e.g. a new attention kernel — that our gate validates before execution. Stretch goal; do not start before B and C land.
16. **Ring `-1` research.** An SVM/VT-x experiment is explicitly out of scope for near-term work; log it as a research item with the same honesty rules.

## Phase E — Verification and science (our differentiator — protect it)

17. **PyTorch parity suite for the Transformer.** Add a host-side golden test: run the same tokenizer + model through PyTorch and our engine, assert bit-exact or ≤tolerance logits across many prompts. `llm.asm` reports `64/64 parity`; we should publish an equivalent number.
18. **Extend AEGIS-X cells.** Add quantization (`fp32` vs `int8`) and Transformer decode (`tok/s`) to the CSV factorial, with the same "forced-but-ineligible is a hard error" rule so every cell still names its true code path.
19. **KVM measurements, not only TCG.** TCG data is honest but unrepresentative. Add a `make bench-kvm` path using `-enable-kvm` (where available) and publish both; our current dashboard correctly marks `comparable: false`, and that discipline should extend to the new cells.
20. **Publish a head-to-head** against `llama.cpp` on the *same host and same quantized model*, with the metric being tokens/s and a fixed prompt set — the only apples-to-apples way to validate the "faster than existing tech" claim.

## Phase F — UX and polish

21. **Finish the native UI.** The GRUB `gfxmode=1024x768` path exists but console fallback is common. Add scrolling, a status bar with live tok/s and temperature controls, and a Braille/ASCII mode for text-only setups (inspired by `llm.asm`'s 80×24 TUI).
22. **Shell usability.** Command history, `models` listing, `bench` re-run from the shell, and a clean fix for the input race from §3.1.

---

# PART 4 — What I would actually do first

If the goal is "make it advanced and powerful" with the highest return on effort, the input-harness and real-MNIST work is already complete. The corrected order is:

```
1. Reference BPE + RoPE + real TinyStories parity  → trustworthy generation
2. Scrollback, glyphs, editing, errors, native tests → reliable operator UI
3. Measured Transformer SIMD, then Q8 + parity cells → measured speed
4. Expanded memory + Qwen3 architecture/tokenizer   → a useful local model
5. Deterministic SMP + persistent KV + UEFI/KVM      → capable deployment
```

Do not use the estimated time or speed multipliers in the older roadmap as
promises. Every result must identify its model, CPU backend, clock, environment,
and comparison baseline. Production hardening additionally requires broad fault
injection, bounded-input testing, repeatable release artifacts, hardware/KVM
validation, and explicit boot/runtime recovery behavior.

**The strategy:** keep our unique, honest, measured-dispatch identity; borrow `llm.asm`'s quantization, parallelism, and parity-testing discipline. That yields a project that is not just a smaller clone but a **measurably better-documented, verifiable, bare-metal AI platform** — with a real 0.6B model, multi-core decode, and a report that can prove every performance claim.

---

## Appendix — Evidence from today's run

| Check | Result |
|---|---|
| `scripts/build.ps1` | Docker image + ISO + host binary built |
| `make test` | 5 C suites + 13 Python tests passed |
| `make bench` | QEMU 26.8 s, 96-line log, `@@BENCH` present, dashboard regenerated |
| `make dispatch-csv` | scalar/avx2/fma cells written (26,990 / 12,325 / 13,302 ns p50) |
| `make probe` | default CPU: no AVX advertised |
| `make probe-max` | CPUID advertises AVX2/FMA but they are 3.25× and 20.64× slower |
| `make run` | 8/8 stages READY, scalar selected, live shell session, clean shutdown |
| Bug found | first piped keystroke dropped (`help`→`elp`, `shutdown`→`hutdown`) |
