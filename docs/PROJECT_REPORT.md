# OS_ONE_NEW_OS — Complete Technical Project Report

> **Post-audit update (2026-11-30):** implementation work has since landed —
> **real trained MNIST artifacts with 491/500 = 98.20% frozen-sample accuracy
> (96.78% full-test)**, a **fourth INT8 Q8_0 kernel** in the measured-dispatch
> registry, security fixes (gate-bypass saturation, hardened downloader),
> exhaustive edge-case suites, a boot-and-shell regression test (`make smoke`),
> and a one-command gate (`make selftest`). Current host and QEMU numbers are in
> Section 7.6 and Section 8; a local proof run is recorded in
> `build/verification-manifest.json`. The detailed change log is
> `docs/IMPLEMENTATION_UPDATE.md`, `docs/Q8_AND_SECURITY.md`, and
> `docs/PASS3_PERFORMANCE_AND_EDGE_AUDIT.md`.

Repository: `OS_ONE_NEW_OS`  
Authoritative source snapshot audited for this report: commit `d22b54b`, dated `2026-11-28`  
Report date: `2026-11-30`  
Scope: local report only. Nothing was pushed to GitHub, no commit was created, and no project source file was changed to produce this document.

---

## 0. How to read this report

This project has six different kinds of truth. Mixing them would make the report look stronger but less honest, so every major claim is labeled:

| Label | Meaning |
| --- | --- |
| **IMPLEMENTED** | Present in current source and compiled by the current `Makefile`. |
| **VERIFIED** | Reproduced locally during this audit on `2026-11-30`. |
| **HISTORICAL CAPTURE** | Older saved experiment from `2026-11-17` or an earlier run. It is evidence of that run, not the current result. |
| **CURRENT CAPTURE** | Trained MNIST artifacts and regenerated dashboard measured on `2026-11-30`. |
| **DEMO** | Synthetic or deterministic fixture used to exercise plumbing, not a real model-quality result. |
| **EXTERNAL REFERENCE** | Claim found in the separate `alesha-pro/llm.asm` repository. Not our result and not independently reproduced here. |
| **PLANNED** | Proposed next work. Not present in current source. |

Two facts must stay separated:

1. The **historical checked-in benchmark** from `2026-11-17` used a `1/10` synthetic smoke test with untrained demo weights. It is not MNIST accuracy. The **current local artifacts and regenerated dashboard** use trained MNIST data and score `491/500 = 98.20%` on the frozen sample set, with `96.78%` on the full MNIST test set in `build/training.json`.
2. The TinyStories work is **implemented and unit-tested with a tiny fixture**, but a fresh full TinyStories ISO boot with a real checkpoint was not reproduced in this audit. The runtime, tokenizer, packaging, and native UI are present and tested; output-quality claims still require a real checkpoint capture.

---

## 1. Executive summary

OS_ONE_NEW_OS is a freestanding x86-64 unikernel that boots through GRUB/Multiboot2 into 64-bit long mode and runs AI code in ring 0. It has no scheduler, no syscall layer, no libc, no filesystem, and no general-purpose host operating system underneath it. Models arrive as GRUB modules, are validated in place, and are consumed directly as typed memory. The project currently contains **three distinct AI execution paths**, not one:

1. **Digit MLP path** — a `784 -> 128 -> 10` ReLU network with scalar, AVX2, AVX2+FMA, and INT8 Q8_0 kernels, measured dispatch, per-kernel correctness gating, and a full benchmark pipeline.
2. **Deterministic character-model service** — a small recurrent character generator behind a reusable arena-backed streaming API with explicit error codes and metrics.
3. **TinyStories Transformer runtime** — a freestanding float32 Transformer with tokenizer, KV cache, RoPE, RMSNorm, greedy decoding, streaming callbacks, packaging validation, and a native framebuffer/VGA console with PS/2 keyboard input.

The central engineering idea is not “put a neural network in an OS.” The stronger idea is: **treat inference as a kernel workload, measure it under the exact environment that runs it, and gate every optimization against a portable reference before trusting it.** The digit MLP dispatcher is the clearest example. CPUID capability is only an eligibility check. The kernel times scalar, AVX2, FMA, and INT8 Q8_0 implementations at boot, compares each candidate against the scalar reference within a per-kernel tolerance, bans failing kernels, and selects the fastest survivor. The project explicitly rejects the naive “AVX2 is advertised, therefore AVX2 is faster” policy because historical probe evidence showed AVX2 and FMA were much slower under QEMU TCG, even when advertised with `-cpu max`.

What has been done so far is substantial: boot and long-mode setup, identity paging, physical frame management, interrupt gates, PS/2 keyboard IRQ, serial console, PIT-calibrated `RDTSC`, module validation, three AI paths, four-kernel measured SIMD/INT8 dispatch, benchmark telemetry, static dashboard generation, model packaging tools, native UI, Windows and Linux workflows, QEMU smoke+edge harnesses, security regressions, and a passing local gate.

The honest boundary is equally important. This is not a production general-purpose OS. It is a compact, research-grade bare-metal AI platform. It targets QEMU and lab environments. It has no disk, no APIC/SMP, no virtual memory beyond identity mapping, no process isolation, no real filesystem, no scrolling console, no validated llama2.c tokenizer parity, no real-checkpoint output-quality proof, and no fresh end-to-end TinyStories QEMU capture in this audit. The Transformer path has no quantized or SIMD kernels; Q8_0 applies only to the digit MLP. Compared with a more extreme assembly-only project such as `llm.asm`, our project is less minimal and less broad in systems reach, but stronger in explainability, measured dispatch evidence, reproducible test structure, packaging checks, and a clean separation between implemented, demonstrated, captured, and planned work.

---

## 2. Why this project exists

Most AI systems are built on top of a mature operating system. That is convenient, but it hides cost: syscalls, schedulers, allocators, filesystems, runtime libraries, language VMs, and drivers all sit between the model and the machine. This project removes those layers and asks a narrower question:

> How little software does a local inference machine need, and what becomes measurable when the model runs directly in ring 0?

That question produces real engineering consequences:

- **No filesystem dependency.** Models are loaded as Multiboot2 modules before the kernel starts. The kernel casts module addresses to typed structures and validates sizes, magic values, checksums, and ranges.
- **No libc dependency.** Formatting, copying, checksums, math approximations, tokenization, inference, and rendering are implemented locally.
- **No dynamic allocation during inference.** The digit path uses fixed typed model/sample structures. The text service uses a 16 KiB aligned arena. The Transformer uses a 2 MiB aligned arena.
- **No assumed fastest kernel.** The digit MLP has four implementations (scalar, AVX2, FMA, Q8_0), and the system chooses by measurement under the current CPU/environment after a correctness gate.
- **No hidden timing model.** Latency comes from fenced `RDTSC`, converted through a PIT channel-2 calibration with an implausible-value rejection range.
- **No host GUI required for the new LLM path.** The kernel can parse a Multiboot linear framebuffer, fall back to VGA text mode, and read keyboard input through IRQ1.

The project is therefore best understood as a **bare-metal AI measurement lab** with an interactive local inference console, not as a desktop replacement or a production hypervisor.

---

## 3. High-level architecture

### 3.1 Boot and execution stack

```text
GRUB / Multiboot2
  |
  | loads kernel.elf + modules:
  |   model.bin, samples.bin, text-model.bin
  |   optional: llm-model.bin, tokenizer.bin, dashboard.flag
  v
boot/boot.S
  | verifies Multiboot magic
  | sets up PML4/PDPT/page directory
  | enables PAE, long mode, SSE2 state
  | loads GDT, jumps to 64-bit long mode
  v
kernel_main()
  | [1/8] COM1 serial console
  | [2/8] IDT exception gates
  | [3/8] physical frame allocator + smoke test
  | [4/8] identity paging + heap smoke test
  | [5/8] module discovery and validation
  |       text service init
  |       optional LLM runtime init
  |       optional native UI init
  | [6/8] TSC calibration via PIT channel 2
  | [7/8] CPUID snapshot + AVX state enablement
  | [8/8] measured digit-kernel dispatch
  v
bench_run()
  | scores frozen samples
  | times 10,000 passes
  | emits human-readable and machine-readable result blocks
  v
mode selection
  |
  +-- dashboard.flag: print result block and exit via QEMU debug port
  |
  +-- LLM + framebuffer: native keyboard/console loop
  |
  +-- serial shell: help/status/predict/ask/run/clear/shutdown
```

### 3.2 Three AI paths

```text
Path A: Digit MLP benchmark
  GRUB module model.bin + samples.bin
    -> ai_model_valid / ai_samples_valid
    -> ai_dispatch: capability -> correctness gate -> timing -> selection
    -> ai_infer_kernel(selected)
    -> argmax digit prediction
    -> bench_run: accuracy, p50/p90/p99, throughput, histogram

Path B: Deterministic character service
  GRUB module text-model.bin
    -> ai_init_arena(16 KiB)
    -> ai_load_model (validates TAI1 header)
    -> ai_generate_stream(prompt, callback, metrics)
    -> callback writes each generated character to serial

Path C: TinyStories Transformer
  GRUB modules llm-model.bin + tokenizer.bin
    -> package header/checksum/dimension validation
    -> 2 MiB arena partitioned into activations, logits, KV cache, token IDs
    -> bounded longest-match tokenization
    -> prefill + greedy decode
    -> callback streams tokens to serial or native framebuffer/VGA UI
```

---

## 4. Boot, linker, and kernel foundation — **IMPLEMENTED**

### 4.1 Multiboot2 entry

`boot/boot.S` contains the Multiboot2 header and asks GRUB for a linear framebuffer with a preferred `1024x768x32` mode. On entry:

- The Multiboot magic `0x36D76289` is checked.
- The Multiboot information pointer is saved.
- A 512-entry page directory is populated with 2 MiB identity mappings.
- `CR4` is configured for the required x86-64/state bits.
- `EFER.LME` is set through MSR `0xC0000080`.
- `CR0` enables paging and protected-mode features.
- A minimal 64-bit GDT is installed.
- The CPU jumps into long mode.
- Segment registers are set, the stack is aligned, `fninit` initializes x87 state, and `ldmxcsr` loads a defined MXCSR value before `kernel_main`.

The linker script places the kernel at `1 MiB`, keeps the Multiboot section, orders `.text`, `.rodata`, `.data`, and `.bss`, and discards unwind/comment sections. The kernel is freestanding and linked with `-nostdlib`.

### 4.2 Eight-stage kernel initialization

`src/kernel.c` implements an explicit boot transcript:

1. Serial console: COM1, 115200 8N1.
2. IDT: 32 CPU exception gates, plus an IRQ1 gate used later.
3. Physical frame allocator: bitmap-based management of the first 1 GiB, with an allocate/free smoke test.
4. Paging: 1 GiB identity map with 2 MiB pages, 64 KiB bump heap, allocation and remap smoke tests.
5. GRUB modules: module ranges are validated for ordering and overlap before use.
6. TSC calibration: PIT channel 2 one-shot countdown over a 50 ms window.
7. CPUID snapshot: AVX/FMA capability and AVX state readiness.
8. Dispatch: measured selection of the digit inference kernel.

This staged design is useful because every subsystem proves itself before the next one depends on it. A bad memory map, invalid module range, failed heap smoke test, invalid model header, or implausible TSC calibration becomes a visible panic or explicit unavailable state instead of silent corruption.

---

## 5. Memory model — **IMPLEMENTED**

`src/memory.c` is intentionally small and predictable.

### 5.1 Physical memory

- Managed range: first `1 GiB`.
- Frame size: `4 KiB`.
- Two bitmaps: one marks usable/free frames, one tracks which frames were actually allocated so spurious frees can be rejected.
- The memory map is read from Multiboot2 tags.
- Reserved regions include low memory below 1 MiB, the linked kernel image, the Multiboot information structure, and every GRUB module range.
- Boot performs a smoke test: allocate one frame, verify the free count changes by exactly one, free it, and verify the count returns.

This is not a full physical memory manager for a general OS. It is a lab-grade allocator with strong validation for the range the kernel actually uses.

### 5.2 Virtual memory

- Boot establishes 512 identity-mapped 2 MiB pages.
- `vmm_map_2m()` can remap a 2 MiB page after validating alignment and bounds, then issues `invlpg`.
- There is no demand paging, no user address space, no page faults, and no copy-on-write.

### 5.3 Heap

- `kernel_heap` is a static 64 KiB aligned array.
- `kmalloc()` uses 16-byte alignment and bump advancement.
- There is no `free()`.

This design is deliberate: inference paths use their own fixed arenas, and the kernel heap is only for simple boot-time needs.

### 5.4 AI arenas

| Consumer | Arena | Alignment | Purpose |
| --- | ---: | ---: | --- |
| Character service | 16 KiB | 64 B | prompt buffer, output buffer, two hidden-state vectors |
| TinyStories runtime | 2 MiB | 64 B | tokenizer index arrays, activations, logits, KV cache, token IDs |

The arenas are static arrays in `kernel_main`, not heap allocations. Bounds checks return explicit error codes such as `AI_SERVICE_ERR_ARENA_EXHAUSTED` and `LLM_ERR_ARENA_EXHAUSTED`.

---

## 6. Interrupts, keyboard, and timing — **IMPLEMENTED**

### 6.1 IDT and exceptions

`boot/isr.S` provides exception stubs and an IRQ stub. `src/interrupts.c` installs 32 CPU exception gates and vector 33 for keyboard IRQ1. Exceptions print vector, error code, and RIP, then panic. There is no scheduler preemption or timer interrupt.

### 6.2 PS/2 keyboard

The native UI path remaps the PIC, unmasks IRQ1, drains stale keyboard data, reads scan codes in `keyboard_irq_handler()`, translates normal/shift/enter/backspace/Escape events, and pushes them into a bounded circular queue. The UI polls that queue and processes input without busy-waiting on the keyboard port.

What exists: IRQ1, bounded queue, lowercase/uppercase, enter, backspace, Escape, prompt editing, and command dispatch.

What does not exist: full USB support, HID report parsing, Unicode input, repeat-rate policy, or a full terminal line editor.

### 6.3 Timing

`src/timer.c` supplies fenced `RDTSC`, PIT channel-2 calibration, and QEMU debug exit.

- Calibration window: 50 ms.
- Sanity range: `100 MHz` to `100 GHz`; implausible results are rejected rather than reported.
- QEMU debug exit writes `0x10 | status` to port `0xF4`, making benchmark completion deterministic under QEMU. On real hardware, the write is harmless and the kernel halts.

---

## 7. Digit MLP and measured SIMD dispatch — **IMPLEMENTED + VERIFIED**

### 7.1 Model and sample format

`include/ai.h` defines a fixed `ai_model_t`:

```text
header: magic 0x41494D4C, version 1, inputs 784, hidden 128, outputs 10
w1[128][784]
b1[128]
w2[10][128]
b2[10]
```

Total model size: `407,100` bytes.

`model.bin` is validated for exact size, magic, version, and dimensions. `samples.bin` is validated for magic, version, count, exact size, labels in `0..9`, and pixel values in `[0,1]`.

The clean-build fixtures are explicitly synthetic seven-segment images generated by `tools/generate_demo_samples.py`, and the weights from `tools/generate_demo_model.py` are explicitly untrained. Those are intentionally used when no trained artifacts exist. The current local `build/` directory contains real MNIST artifacts generated by `tools/train_mnist.py`: `build/training.json` records a `784-128-10` ReLU model with `101,770` parameters, trained for 4 epochs with Adam, batch size 128, learning rate `0.001`, and seed 7. Full-test accuracy was `96.78%`; the frozen 500-image sample accuracy was `98.20%` (`491/500`).

### 7.2 Four kernels

| Kernel | Source | Compilation | Role |
| --- | --- | --- | --- |
| `scalar` | `src/kernels_scalar.c` | `-mno-avx` | portable reference, four-accumulator unroll |
| `avx2` | `src/kernels_avx2.c` | `-mavx2` | 256-bit vector math |
| `fma` | `src/kernels_fma.c` | `-mavx2 -mfma` | fused multiply-add |
| `q8` | `src/kernels_q8.c` | `-mno-avx` | INT8 Q8_0 weights, per-32-block scales, FP32 activations |

Each kernel is in its own translation unit. The dispatcher itself contains no YMM instructions, so it remains safe on CPUs where AVX state is not usable.

### 7.2.1 The Q8_0 kernel

`src/kernels_q8.c` adds a fourth dispatch candidate that is mostly a compression and cache story rather than an ISA story.

- **Format.** Weights are quantized to symmetric INT8 with one float scale per 32-element block, matching llama.cpp's Q8_0 block layout. Activations stay FP32, so the accumulation is `float code * float activation`, not a pure integer dot product.
- **Why activations stay FP32.** Design studies measured that quantizing activations changed 379–422 of 500 predictions, while weight-only quantization changed zero. The input vector is where small numeric differences become decisions.
- **Cache.** The first implementation re-quantized all 101,632 weights on every inference: ~66x slower than scalar on host, ~8.9x slower under QEMU TCG. The current version quantizes once per immutable model, keyed on model pointer plus an immutable-content fingerprint, and reuses the codes. `ai_q8_invalidate()` forces a rebuild if a future feature mutates the model in place.
- **Gate.** Q8 is inherently lossier than float reordering, so it uses `AI_KERNEL_Q8_GATE_DIFF = 200,000` scaled units instead of the float gate of `500`. Measured worst diff is `69,403` over all 500 frozen samples and `32,407` on the dispatch calibration input, with `0/500` argmax disagreements.
- **Eligibility.** Portable C11 with no ISA requirements, so Q8 is always eligible, like scalar.

Q8 is *not* faster than the float kernels, and the project does not pretend otherwise. On the host it is roughly 5x slower than scalar after caching; under QEMU TCG it is about 1.2–1.4x slower. Its value is format and plumbing proof: it demonstrates that a quantized kernel can be added, gated, measured, and correctly rejected by the dispatcher when it loses on speed.

### 7.3 Capability is not decision

`src/cpuid.c` takes a CPUID snapshot and enables AVX state in the unikernel. It treats CPUID carefully:

- `CPUID.1.ECX[26]` XSAVE and `ECX[28]` AVX are static capability gates.
- `ECX[27]` OSXSAVE is dynamic and mirrors `CR4.OSXSAVE`; it must not be used before state setup.
- `CR4.OSXSAVE` must be set before `XSETBV`.
- `XCR0` must enable x87, SSE, and AVX before VEX instructions are legal.

`ai_kernel_eligible()` permits scalar and Q8 always, AVX2 only when AVX2 plus AVX state are ready, and FMA only when AVX2, FMA, and AVX state are ready.

### 7.4 Correctness gate and timing policy

`src/ai.c` implements the policy:

1. Produce a scalar reference output on a deterministic fixed calibration input.
2. For each eligible kernel, compute its output.
3. Convert the worst absolute output difference to integer-scaled units (`AI_DIFF_SCALE = 1,000,000`). The conversion saturates to `UINT32_MAX` on huge or non-finite values, so an out-of-range candidate can never wrap to a small value and sneak past the gate.
4. Ban any float kernel whose difference exceeds `AI_KERNEL_GATE_DIFF = 500`, and any Q8 candidate whose difference exceeds `AI_KERNEL_Q8_GATE_DIFF = 200,000`.
5. Warm up each kernel 8 times.
6. Time 3 trials of 16 passes each.
7. Record the best per-pass cycle count.
8. Select the fastest surviving kernel.

The calibration input is generated from a fixed LCG-like pattern in source, so the dispatch decision is reproducible from code alone.

### 7.5 Benchmark methodology

`src/bench.c` performs:

- One first inference measured from kernel entry.
- Warmup passes.
- Accuracy scoring over the frozen sample set.
- 10,000 individually timed passes using fenced `RDTSC`.
- Nearest-rank p50, p90, p99, min, max, and mean.
- A 16-bucket histogram.
- Throughput derived from total timed time.
- A checksum over 64 extra predictions so the compiler cannot elide forward passes.
- A `@@BENCH_BEGIN ... @@BENCH_END` machine-readable block.

The host baseline in `src/host_bench.c` uses the same engine objects and the same model/sample bytes. It supports `--kernel scalar|avx2|fma|q8`, `--passes`, `--json`, and `--csv`, which enables factorial comparison rather than a single anecdotal bar chart.

### 7.6 VERIFIED result — `2026-11-30`

Full `make test` passed. It ran:

- `build/test-ai`
- `build/test-dispatch`
- `build/test-edge-cases` (8 groups)
- `build/test-ai-service`
- `build/test-llm-runtime`
- `build/test-ui`
- 13 Python tests, including `tests/test_security.py` (3 security regressions)

Dispatch equivalence output:

```text
cpu: avx=1 avx2=1 fma=1 state=1
scalar   worst diff        0 / 500  argmax mismatches 0 / 500
avx2     worst diff        9 / 500  argmax mismatches 0 / 500
fma      worst diff        7 / 500  argmax mismatches 0 / 500
q8       worst diff    69405 / 200000  argmax mismatches 0 / 500
dispatch equivalence passed
```

A fresh host benchmark under WSL2 on an `Intel(R) Core(TM) 5 210H`, generated as ignored artifact `build/verification-host.json`, produced:

| Metric | Value |
| --- | ---: |
| Timestamp | `2026-11-30T15:32:19Z` |
| Selected kernel | `avx2` |
| Eligible / measured / banned masks | `15 / 15 / 0` (all four kernels) |
| Dispatch cycles: scalar / AVX2 / FMA / Q8 | `51,524 / 23,293 / 32,094 / 288,985` |
| Scaled difference: AVX2 / FMA / Q8 | `3 / 1 / 32,407` |
| Passes | `10,000` |
| Samples | `500` real MNIST images |
| Correct | `491 / 500 = 98.20%` |
| p50 / p90 / p99 | `10,427 ns / 16,562 ns / 77,997 ns` |
| min / mean / max | `10,031 ns / 13,544 ns / 291,054 ns` |
| Throughput | `73,828 inferences/s` |
| Boot-to-first-inference | `322,857,831 ns` |
| Process RSS | `4,079,616 B` |

Masks are bitfields over the four kernels: `15` means scalar, AVX2, FMA, and Q8 were all eligible and measured. A host run from an earlier pass recorded masks of `7` when only three kernels existed; both are consistent with the registry at their respective times.

Current builds were also verified up to date:

- `build/kernel.elf`: `81,400` bytes as an ELF file on disk.
- `build/host-bench`: `35,776` bytes.

The local end-to-end hash manifest is `build/verification-manifest.json`. It binds the verification run to:

- `git_head`: `d22b54b477e7d7abbdcc815052ebdf3fccf76902`
- `kernel.elf` SHA-256: `05c0ffd8464d2991bcb6c1fb1e69df325a29994bbe3b25e24d6474688d9c110a`
- `model.bin` SHA-256: `73f77e7bb6c7c5086f068012f75307639f8c055b51e33144dacc6aeed55ed97d`
- `samples.bin` SHA-256: `36cc0129976656a40ca4d1ce796cf386c2eb0c75a46e8cad8f64571b0e739646`
- `host-bench` SHA-256: `4ca5a9ee094da148c4c57f963ffbcd7eca0edbdcfa06f7f53b38bd5131cb6dce`

The manifest was produced by a local helper, `scripts/verify-local.sh`, which runs only existing Makefile targets plus the host benchmark and does not touch git remotes.

The ELF file size is not the same as the linked runtime memory span reported by the benchmark block, which includes BSS/page-table regions.

---

## 8. Current and historical dashboard captures — **CURRENT + HISTORICAL CAPTURE**

`dashboard/data/results.json` was generated on `2026-11-30T14:32:25Z` from the current trained MNIST artifacts. Earlier variants of the dashboard used a `1/10` synthetic smoke test; that older result remains useful only as evidence of plumbing, not model quality.

| Metric | Unikernel under QEMU TCG | Native host |
| --- | ---: | ---: |
| Scenario | `MNIST MLP forward pass` | `MNIST MLP forward pass` |
| Selected kernel | `scalar` | `avx2` |
| Correct | `491 / 500 = 98.20%` | `491 / 500 = 98.20%` |
| p50 latency | `1,203,530 ns` | `7,954 ns` |
| p90 latency | `1,608,660 ns` | `8,319 ns` |
| p99 latency | `1,921,180 ns` | `11,698 ns` |
| Throughput | `767/s` | `121,796/s` |
| Boot-to-first-inference | `1,795,844,850 ns` | `32,886,750 ns` |
| Jitter ratio (p99/p50) | `1.596` | `1.471` |
| CPU | QEMU Virtual CPU version 2.5+ | Intel(R) Core(TM) 5 210H |
| AVX advertised | no | yes |

The dashboard capture and the host verification run are separate executions with different timestamps and different QEMU/host conditions. Their percentiles should not be merged into a single distribution. Compare medians and ratios, not microsecond digits.

The dataset itself still says `comparable: false`. That is correct. QEMU TCG emulates guest instructions; the host runs on silicon. The latency gap records those two environments and their code paths. It is not a like-for-like “unikernel is faster/slower than Linux” claim.

The historical probe evidence summarized in the README is also important: with QEMU TCG `-cpu max`, AVX2 and FMA were advertised but measured slower; on native silicon, AVX2 was faster. That is why the measured dispatcher exists.

---

## 9. Character-model service — **IMPLEMENTED + VERIFIED**

`include/ai_service.h` and `src/ai_service.c` define a reusable kernel text service with explicit status codes:

- `ai_init_arena()`
- `ai_load_model()`
- `ai_generate_stream()`
- `ai_get_metrics()`
- `ai_service_status_string()`

The service is arena-backed and does not copy model weights. It validates:

- non-null service and arena,
- minimum arena size and alignment layout,
- model pointer and exact size,
- magic `0x31494154`, version, vocabulary `42`, hidden size `128`, and reserved field,
- prompt length,
- output capacity,
- generation limit,
- callback presence and callback failure.

The demo character model from `tools/generate_demo_text_model.py` is deterministic. It maps a few trigger characters to fixed canned responses using hand-placed weights. It demonstrates:

- arena layout,
- model validation,
- bounded prompt/output handling,
- recurrent hidden-state updates,
- one-character-at-a-time streaming callbacks,
- metrics accumulation.

It does **not** demonstrate general language understanding. Calling it a useful LLM would be false. Calling it a clean kernel service demonstration is accurate.

---

## 10. TinyStories Transformer runtime — **IMPLEMENTED + VERIFIED WITH FIXTURE**

### 10.1 Runtime design

`include/llm_runtime.h` defines exact limits:

| Constant | Value |
| --- | ---: |
| Model magic | `0x314D4C4C` |
| Tokenizer magic | `0x315A544B` |
| Format version | `1` |
| Context limit | `128` tokens |
| Output limit | `128` tokens |
| Runtime arena | `2 MiB` |

`src/llm_runtime.c` implements:

- FNV-like checksum validation.
- Fixed little-endian-compatible header interpretation through packed C structs.
- Model dimension validation: heads, KV heads, divisibility, vocabulary bounds, context, shared-classifier flag, and exact payload size.
- Source-context clamping to the runtime context limit.
- Tokenizer validation: header, vocabulary match, token lengths, maximum token length, exact records size, checksum.
- Arena cursor allocation with 64-byte alignment and overflow checks.
- Activation vectors: `x`, `next`, `norm`, `q`, `k`, `v`, `att`, FFN temporaries, logits.
- Key/value caches sized by `layers * context * kv_dim`.
- Matvec, RMSNorm, RoPE, attention, SiLU-style FFN gate, residual adds, final logits.
- Greedy argmax decoding.
- Prompt tokenization and prefill.
- Streaming callback per generated token.
- Metrics: validation, tokenization, prefill, generation, last-token cycles, prompt/generated token counts, arena usage.

### 10.2 Freestanding numeric choices

The runtime avoids libc math. It uses:

- Newton-style reciprocal square root approximation from the classic bit trick plus two refinement steps.
- Polynomial sine and cosine with angle wrapping.
- Bounded exponential approximation using a 12-term series with clamping.
- A stable softmax path subtracting the maximum attention score.
- Plain scalar matrix-vector loops.

These choices reduce dependency and keep the runtime portable in the freestanding environment. They are not a proof of numerical parity with PyTorch or llama2.c.

### 10.3 Tokenizer boundary

The tokenizer uses a bounded longest-match scan over vocabulary records. It is not a validated replica of llama2.c's BPE procedure. This is one of the most important limitations to state plainly: packaging and runtime correctness tests do not prove that real TinyStories prompts produce high-quality or reference-equivalent text.

### 10.4 Packaging pipeline

`tools/package_tinystories.py` validates a llama2.c-style checkpoint and tokenizer before producing kernel-ready binaries:

- Checks config fields and supported bounds.
- Computes expected float count from model dimensions.
- Handles positive vocabulary as shared classifier and negative vocabulary as separate classifier.
- Rejects truncated or trailing tokenizer data.
- Rejects embedded NUL bytes in tokens.
- Writes flat model/tokenizer packages with magic, version, header size, vocab/context metadata, and payload checksum.
- Writes a manifest with SHA-256 hashes and byte sizes.
- Supports `--validate-only`.

Python tests in `tests/test_package_tinystories.py` cover successful packaging, truncated checkpoints, and vocabulary mismatch rejection. The C test `tests/test_llm_runtime.c` builds a tiny 2-token model and confirms initialization, generation callback behavior, token counts, and metrics.

### 10.5 Boot integration

`grub/grub-llm.cfg` loads:

```text
kernel.elf
model.bin          model
samples.bin        samples
text-model.bin     text-model
llm-model.bin      llm-model
tokenizer.bin      tokenizer
```

The kernel requires the LLM model and tokenizer modules to be paired; if one is missing without the other, it panics. If both are present, it initializes the runtime before timing and benchmark execution.

`scripts/llm-os.ps1` downloads a checkpoint if needed, packages and validates it, builds the LLM ISO, then launches GUI QEMU when available or a serial fallback otherwise. This workflow is implemented, but a fresh full run was not reproduced in this environment.

---

## 11. Native UI — **IMPLEMENTED**

`src/ui.c` adds a kernel-owned console that does not depend on a host GUI.

### 11.1 Display modes

The Multiboot2 framebuffer tag is parsed safely. Two modes are supported:

1. **VGA text mode** at `0xB8000`, 80x25, 16-bit cells.
2. **Linear framebuffer mode**, 32 bpp, at least 640x400, with a valid pitch.

The framebuffer path computes columns and rows from an 8x16 glyph grid. It renders a small bitmap font directly into pixels.

### 11.2 Console behavior

- Clears to a fixed dark background.
- Writes characters through a cursor.
- Wraps at the right edge.
- Supports `help`, `status`, `clear`, `shutdown`/`exit`, and `ask TEXT`.
- Streams generated Transformer tokens as they arrive.
- Reports generation cycles through `status`.
- Records rendering cycles.

### 11.3 Honest UI limitation

The current UI clears the display when it reaches the bottom boundary. It does not implement a true scrolling terminal. The `PLAN.md` description of “line wrapping, scrolling, and prompt editing” is partly aspirational: wrapping and basic prompt editing exist; scrolling does not.

---

## 12. Tooling, modes, and CI — **IMPLEMENTED**

### 12.1 Build targets

The `Makefile` provides:

| Target | Purpose |
| --- | --- |
| `all` | build ISO and host benchmark |
| `iso` | standard benchmark/AI OS ISO |
| `llm-iso` | TinyStories ISO |
| `smoke` | boot QEMU, run the 6-check shell smoke *and* the 12-case shell edge harness |
| `selftest` | `test + smoke + bench`, the one-command local gate |
| `demo` | replace artifacts with explicit synthetic fixtures |
| `train` | train real MNIST artifacts with PyTorch |
| `download-model` | download TinyStories checkpoint/tokenizer |
| `convert-model` | package TinyStories artifacts |
| `validate-model` | validate packaged artifacts |
| `test` | 6 C suites, 13 Python tests, 3 security regressions |
| `run` / `ai-os` | interactive serial AI OS |
| `bench` / `dashboard-mode` | capture and regenerate dashboard |
| `dispatch-csv` | forced-kernel host factorial rows (scalar/avx2/fma/q8) |
| `probe` / `probe-max` | capability and speed probe evidence |
| `serve` | optional static dashboard server |

### 12.2 Test surface

The current `make test` target runs six native C suites plus the Python set:

| Suite | What it proves |
| --- | --- |
| `test-ai` | Model/sample validation and end-to-end accuracy |
| `test-dispatch` | Every eligible kernel agrees with scalar: exact argmax, gated logits |
| `test-edge` | 8 groups of adversarial inputs, including Q8 cache invalidation |
| `test-ai-service` | Arena-backed character service validation and streaming |
| `test-llm-runtime` | Transformer fixture init, generation, and metrics |
| `test-ui` | Framebuffer/VGA console behavior |
| `test_security.py` | Gate saturation, URL-scheme rejection, SHA-256 pin validation |
| Python `test_*.py` | Packaging, demo fixtures, report generation, TinyStories |

### 12.3 Windows scripts

- `scripts/build.ps1` builds the Docker toolchain and runs `make all`.
- `scripts/ai-os.ps1` boots interactive AI OS mode.
- `scripts/dashboard-mode.ps1` runs benchmark capture and report generation.
- `scripts/llm-os.ps1` prepares, packages, validates, boots, and optionally launches the native GUI.
- `scripts/verify-local.sh` runs `make test`, builds kernel/host-bench, executes a host benchmark, and writes `build/verification-manifest.json` with artifact hashes.

### 12.4 Docker and CI

`Dockerfile.toolchain` provides Debian Bookworm with build tools, GRUB, xorriso, QEMU, and Python. `.github/workflows/ci.yml` installs kernel/emulator dependencies and runs `make test`, `make bench`, `make dispatch-csv`, and `make probe`, then uploads artifacts. `make smoke` is also wired into CI.

This audit did not rerun QEMU-dependent targets directly; the checked-in dashboard is the current QEMU capture, and the shell smoke and edge harnesses are wired into `make smoke` and CI.

---

## 13. What we have done so far — direct answer

The project has moved well beyond a bootable demo. So far, we have:

1. **Built a real boot path.** GRUB/Multiboot2 loads a 64-bit freestanding kernel that enters long mode, sets up identity paging, initializes SSE2 state, and calls a structured kernel main.

2. **Built core kernel services.** Serial output, formatted reporting, IDT exception handling, physical frame allocation with smoke tests, a bounded bump heap, 2 MiB page mapping, and PIT-calibrated timing all exist.

3. **Implemented a complete digit-inference pipeline.** The kernel validates and consumes a `784-128-10` model, scores samples, times 10,000 passes, computes percentiles and histograms, and emits machine-readable benchmark blocks.

4. **Implemented measured adaptive dispatch.** Scalar, AVX2, FMA, and INT8 Q8_0 kernels are separated by translation unit and ISA flags. Eligibility, correctness gates (including a NaN/overflow-safe saturation path and a separate Q8 gate), per-kernel timing, banning, and selection are recorded and reported.

5. **Built a matched host baseline.** The same inference engine compiles as a Linux/WSL process with identical weights and samples, including forced-kernel and CSV modes for factorial comparison across all four kernels.

6. **Built a reusable character-AI service.** A 16 KiB arena-backed API provides validation, bounded generation, callbacks, error codes, and metrics.

7. **Built a Transformer runtime.** A 2 MiB arena-backed freestanding TinyStories-style runtime supports checksummed packages, tokenizer records, KV cache, RoPE, RMSNorm, greedy decoding, streaming output, and detailed metrics.

8. **Built model tooling.** Checkpoint download, validation, package generation, checksums, manifests, and Python tests exist for the TinyStories path. Downloader hardening restricts URL schemes to HTTPS and supports optional pinned SHA-256 checks.

9. **Built native UI and input.** The kernel can render to a Multiboot framebuffer or VGA text buffer, poll a PS/2 keyboard queue, accept prompts, and stream generated tokens directly on the guest display.

10. **Built reproducible workflows.** Windows PowerShell scripts, Docker toolchain, Linux Make targets, CI workflow, demo fixture generators, `make smoke` (shell smoke + 12-case edge harness), `make selftest`, and static dashboard generation are in place.

11. **Verified the current source.** Full `make test` passes. Four kernels agree on every argmax over 500 samples, the edge-case suite passes 8 groups, 3 security regressions pass, 13 Python tests pass, and the Transformer and UI fixture tests pass.

12. **Kept the evidence honest.** The report separates source implementation, synthetic demos, fresh host verification, current QEMU captures, external references, and planned work.

---

## 14. Security hardening and problems encountered — **IMPLEMENTED + VERIFIED**

Production level means the system fails honestly, not conveniently. Passes 2 and 3 hardened the kernel and tooling after a source audit and live edge-case runs.

| Problem | Impact | Fix | Evidence |
| --- | --- | --- | --- |
| Gate bypass via float→uint32 cast | A NaN/huge diff could wrap to a small value and let a wrong kernel pass | `ai_output_diff()` saturates to `UINT32_MAX` on non-finite/overflow | `tests/test_security.py`, `tests/test_edge_cases.c` |
| Unrestricted URL scheme in model downloader | `file:`/`data:` URLs could be fetched | HTTPS-only allowlist, redirect scheme re-check, optional pinned SHA-256 before promotion | `tests/test_security.py` |
| Q8 re-quantized every inference | ~66x slower than scalar on host, ~8.9x under TCG; evidence existed but speed was misleading | Cache quantized weights per immutable model; `ai_q8_invalidate()` for explicit rebuild | pass-3 measurements, Q8 cache edge tests |
| Non-finite weights accepted at load | NaN could poison scalar reference, ban all candidates, produce silent wrong argmax | Full finite sweep in model validation | edge-case suite |
| JSON brand unescaped | CPUID brand with `"` or `\` could emit invalid JSON | Route through JSON escaping | host bench/report tests |
| Null-pointer gaps | `serial_write(NULL)`, NULL cycle callback, NULL parse crashed | Guarded at boundaries | edge-case suite |
| QEMU wrappers fragile | Prompt timeout, BrokenPipe, bad arg splitting, ignored flags | Monotonic clock, abort-on-first-failure, `shlex.split`, guarded I/O | `tools/shell_smoke.py`, `tools/shell_edge.py` |
| Q8 fingerprint sampled only 18 weights | A mutation to an unprobed weight could reuse stale codes if not invalidated | Contract documented and tested: mutate unprobed weight + invalidate + output changes | edge-case suite group 7 |

Edge coverage now includes 8 C edge-case groups, 12 QEMU shell edge cases, and 3 security regressions, all wired into `make test`/`make selftest`.

## 15. Comparison with `alesha-pro/llm.asm` — **EXTERNAL REFERENCE**

The linked repository is a separate project. Its README describes:

| Area | `llm.asm` README claim |
| --- | --- |
| Qwen3 inference | Qwen3-0.6B Q8 inference, 15.1 KB binary, pure x86-64 NASM |
| Bare-metal OS | 25.4 KB bootable OS, KVM/QEMU/Proxmox examples |
| Trainer | Mini-GPT trainer in assembly with Braille TUI |
| Advanced systems | Ring `-1` hypervisor/kernel surgeon and eBPF LSM experiments |
| Performance | Qwen3-0.6B decode figures reported on AMD EPYC, including speedups over llama.cpp |
| Stack | Zero C, zero libc, zero dependencies in core assembly components |

Those are their claims, not our measurements. They were not independently reproduced here.

### 15.1 Where `llm.asm` is more aggressive

- It targets a much larger real model: Qwen3-0.6B versus our small MLP/demo and `stories260K` focus.
- It implements substantial components in pure assembly, minimizing binary size.
- It demonstrates SMP/KVM and Proxmox-style deployment in its bare-metal OS phase.
- It includes a from-scratch trainer and advanced ring `-1`/eBPF projects beyond our current scope.
- Its quantized inference path is a pure INT8×INT8 AVX2 implementation with far higher reported token throughput than our current FP32 MLP/Transformer work. Our Q8_0 kernel is weight-only, activation-FP32, and exists to prove the measurement/gating path, not to win a speed contest.

### 15.2 Where our project has its own strength

Our project is less extreme, but it has a different kind of discipline:

- **Three AI paths with distinct purposes** are clearly separated instead of being presented as one generic LLM story.
- **Measured dispatch with a correctness gate** is explicit, source-readable, and reflected in both boot output and host JSON.
- **Matched host/unikernel methodology** uses the same engine objects and frozen inputs.
- **Packaging validation is strict**, with checksums, manifests, and negative tests.
- **Evidence labeling is explicit**, avoiding inflated accuracy or false comparisons.
- **Native UI integration is inside the kernel**, with serial fallback and keyboard IRQ.

### 15.3 What we should learn from it

The right lesson is not “rewrite everything in assembly.” The right lesson is to raise the ambition in specific, measurable layers:

1. Move from float32 toy/micro models to quantized real models.
2. Add SIMD paths for the Transformer, not only the digit MLP.
3. Add SMP and better boot-time hardware discovery.
4. Build an in-kernel trainer or at least a reproducible export pipeline with stronger golden tests.
5. Expand from QEMU TCG to KVM and real-hardware matrices.
6. Prove parity against reference implementations with generated prompts and numerical tolerances.

---

## 16. Production-level upgrade roadmap — **PLANNED**

This is the advanced path that turns the current project from a strong lab system into a production-grade research platform.

### Phase 0 — Evidence and documentation cleanup

Acceptance criteria:

- README and `PLAN.md` are reconciled with current source.
- Every benchmark artifact has dataset, weights hash, sample count, command line, CPU, QEMU version, and timestamp.
- Synthetic results cannot be mistaken for MNIST results.
- Saved dashboard captures remain immutable historical artifacts.

### Phase 1 — Correctness hardening

Acceptance criteria:

- Fuzz model/tokenizer/module headers with malformed sizes and values.
- Add golden-output tests for Transformer blocks against a Python reference.
- Verify tokenizer behavior against the source llama2.c tokenizer on fixed corpora.
- Add boot-time self-test command that runs all validation paths.
- Add CI assertions that banned kernels are never selected.

### Phase 2 — Transformer performance

Acceptance criteria:

- Add scalar, AVX2, and FMA matvec kernels with the same dispatch/gate discipline used by the digit MLP.
- Extend quantization from the MLP-only Q8_0 proof to the Transformer path, with a true integer dot-product option and per-channel/per-block scales where appropriate.
- Benchmark prefill and decode separately.
- Add a 16-bucket histogram and p50/p90/p99 for token latency.
- Publish parity tests: quantized output versus float reference within declared tolerance and with zero argmax/class-token regressions on the fixed corpus.

### Phase 3 — Memory and isolation

Acceptance criteria:

- Replace fixed 1 GiB identity mapping with a richer page table layout.
- Add guarded arenas and stack canaries where compatible with freestanding rules.
- Add separate kernel and AI arenas with explicit ownership.
- Add out-of-memory failure injection tests.
- Add optional supervisor/user separation for later process experiments.

### Phase 4 — SMP and interrupt depth

Acceptance criteria:

- Discover CPUs through ACPI or Multiboot-related tables.
- Initialize APIC and timer interrupts.
- Add a simple per-CPU state structure.
- Keep AI inference deterministic under SMP or explicitly document reduction-order differences.
- Benchmark single-core versus multi-core prefill.

### Phase 5 — Storage and model lifecycle

Acceptance criteria:

- Load models from a minimal read-only boot filesystem or validated initrd instead of only GRUB modules.
- Verify signed manifests at boot.
- Support multiple packaged models in one ISO.
- Add model hot-selection through the shell.
- Add safe fallback from an invalid model package to the known-good demo.

### Phase 6 — UX

Acceptance criteria:

- Implement real scrolling for framebuffer and VGA text modes.
- Add Unicode-aware output or a clearly documented ASCII boundary.
- Improve prompt editing with left/right navigation and history.
- Render token latency and arena usage live.
- Add a serial-only mode that mirrors the native UI faithfully.

### Phase 7 — Verification matrix

Acceptance criteria:

- CI runs QEMU TCG, QEMU KVM where available, and at least one real-hardware runner.
- CI records CPU brand, QEMU version, BIOS/UEFI mode, framebuffer mode, and kernel hash.
- CI builds both synthetic and trained artifacts.
- CI runs full TinyStories ISO boot with a checked-in small checkpoint.
- CI rejects any report whose artifact hashes do not match its inputs.

### Phase 8 — Advanced experiments

Only after the above:

- Explore hypervisor-level AI observation, following the spirit of `llm.asm` phase 4 but with explicit safety boundaries.
- Explore eBPF-style in-kernel inference only with strict verifier rules and integer-only models.
- Do not add ring `-1` or kernel patching experiments to the main production path without a separate safety envelope.

---

## 17. Current limitations — read this before presenting

1. **QEMU captures are environment-bound.** The checked-in dashboard is a real captured QEMU TCG run, but it is not a like-for-like comparison with the host. Always report the CPU emulation mode with the number.
2. **No full TinyStories checkpoint boot in this audit.** The runtime and packaging are tested with fixtures.
3. **Real MNIST is now reproduced in the local artifacts and dashboard.** The frozen set scores `491/500 = 98.20%`, and the full test set scores `96.78%`. Synthetic smoke fixtures remain available through `make demo` and must never be presented as model quality.
4. **No production OS facilities.** No disk, no scheduler, no APIC/SMP, no process model, no syscalls, no USB, no networking.
5. **No full llama2.c tokenizer parity.** Current tokenization is a bounded longest-match implementation.
6. **No Transformer quantization or SIMD dispatch.** AVX2/FMA dispatch and Q8_0 quantization apply only to the digit MLP. The Transformer path remains scalar FP32.
7. **No scrolling UI.** The native console clears at the bottom boundary.
8. **Memory scope is narrow.** First 1 GiB only, identity mapping, bump heap, fixed arenas.
9. **Output quality is unproven.** Without a real checkpoint and reference comparison, generated TinyStories text quality cannot be claimed.
10. **Some docs still carry older wording.** `PLAN.md` and parts of the guides predate the current source and the trained-artifact update, especially around interrupts, native UI, and LLM status.

---

## 18. Commands and operating instructions

### Windows, Docker toolchain

```powershell
.\scripts\build.ps1
.\scripts\ai-os.ps1
.\scripts\llm-os.ps1
.\scripts\llm-os.ps1 -Gui
.\scripts\llm-os.ps1 -Serial
.\scripts\dashboard-mode.ps1
```

### Linux / Debian / Ubuntu / WSL

```sh
make test
make smoke
make bench
make selftest
make all
make ai-os
make dashboard-mode
make dispatch-csv
make probe
make probe-max
sh scripts/verify-local.sh
```

`make smoke` boots the OS in QEMU, waits for `kernel> `, sends deterministic shell commands, verifies their output, checks for a lost first byte, and requires a clean QEMU debug exit. It also runs the 12-case shell edge harness. `make selftest` is the authoritative one-command gate: `test + smoke + bench`. `scripts/verify-local.sh` runs the non-QEMU local proof path and writes `build/verification-manifest.json` with artifact hashes.

### Real MNIST artifacts

```sh
python -m pip install -r requirements-train.txt
python tools/train_mnist.py --output-dir build
```

### TinyStories artifacts

```sh
make download-model
make convert-model
make validate-model
make llm-iso
```

### Interactive serial shell

```text
help
status
predict 0
ask hello
ask status
run
clear
shutdown
```

When a real TinyStories package is present, `ask` routes to the Transformer runtime instead of the deterministic character service.

---

## 19. Final assessment

OS_ONE_NEW_OS is not a toy “hello world” kernel, and it is not a production operating system. It sits in a more interesting middle ground: a compact, auditable, freestanding AI machine where boot code, memory, timers, dispatch policy, model formats, inference loops, native UI, and benchmark evidence are all visible in one repository.

The strongest completed work is the combination of:

- a working ring-0 boot and module pipeline,
- four digit-kernel implementations with measured correctness-gated dispatch (scalar, AVX2, FMA, Q8_0),
- a matched host benchmark methodology across those four kernels,
- real MNIST training with `96.78%` full-test accuracy and `98.20%` frozen-sample accuracy,
- a QEMU shell regression test (6 smoke checks + 12 edge cases) and a one-command `make selftest` gate,
- security regressions covering gate saturation and downloader hardening,
- validated TinyStories packaging and a freestanding Transformer runtime,
- native framebuffer/VGA input and output,
- and a test suite that passes today.

Compared with `llm.asm`, the project is less minimal, less assembly-pure, and less ambitious in current model scale and systems reach. Its advantage is clarity: every layer is explained, status is separated from aspiration, and the benchmark story is built around evidence rather than slogans.

The right next move is not to inflate claims. It is to keep the existing discipline and use it to add a true integer Transformer dot product, stronger tokenizer parity, SMP, better UI, and a real end-to-end TinyStories capture. That is how this becomes not just unique, but durable.
