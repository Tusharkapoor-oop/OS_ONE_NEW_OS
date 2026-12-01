# Project Status & Advanced Evolution Strategy

> **AUTHORITATIVE CURRENT STATUS (2026-11-30, pass 3):** the "roadmap" items
> below have landed. The project now has **four kernels** (`scalar`, `avx2`,
> `fma`, and INT8 weight-only `q8`), the checked-in artifacts are **real MNIST**
> (491/500 = 98.20%), `make smoke`/`make selftest` exist, and Q8 uses a
> dedicated gate (200000). Q8's weights are now cached once per immutable model
> (no longer re-quantised every inference). For verified facts see
> `docs/Q8_AND_SECURITY.md`, `docs/IMPLEMENTATION_UPDATE.md`, and `README.md`.
> Statements below that say Q8/quantisation/trained-default are "future work"
> are historical and superseded.

*Written after a full end-to-end run on 2026-11-30, with a source-level study of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm).*
*This document supersedes `ADVANCEMENT_PLAN.md` with deeper, verified technical detail.*

---

## Executive summary

> **Current local state (2026-11-30):** this remains a working research
> prototype, not a production-hardened operating system. All work is local;
> no commit, push, or GitHub mutation was made. `make test smoke` was rerun:
> all five C suites, 13 Python tests, and six real-QEMU serial-shell checks
> pass. The local MNIST artifacts now evaluate at **96.78% over the full
> 10,000-image test set** and **491/500 (98.20%) over the frozen 500-image
> sample set**, with matching native/kernel predictions. The prompt-aware
> shell harness supersedes the earlier early-piped-input investigation. See
> `IMPLEMENTATION_UPDATE.md` for that implementation pass.
>
> **Next milestone:** prove TinyStories correctness and finish the native
> console before performance work. The runtime still uses longest-match
> tokenization, discards tokenizer merge scores, and computes RoPE frequencies
> incompatibly with llama2.c; no real-model golden parity has been reproduced.
> The framebuffer clears the display when scrolling, maps lowercase to
> uppercase, lacks ordinary punctuation/editing/history, and ignores native
> generation failures. Q8, SMP, Qwen3, persistent multi-turn KV state, and
> on-target training below are roadmap items—not existing capabilities.

We have a working, fully bootable bare-metal AI unikernel that has been **run end-to-end today**: build, all tests, an end-to-end QEMU benchmark, a factorial dispatch experiment, a CPU capability probe, and a live interactive shell. Its defining contribution is a **measured, correctness-gated dispatch engine** whose correctness was demonstrated live: under QEMU with `-cpu max`, CPUID advertises AVX2/FMA, yet those kernels run **3.25× and 20.6× slower** than tuned scalar while returning numerically identical results.

`llm.asm` is a 4k-star project that takes a different path: **100% hand-written NASM, zero C, extreme minimalism (15 KB inference ELF, 25 KB OS), a 0.6B-parameter Qwen3 model, SMP, INT8 AVX2 kernels, on-target training, and hard PyTorch parity**. Its claimed edge is raw performance (126.8 tok/s, +18–36% over llama.cpp) and breadth ("AI where it doesn't belong": bare metal, ring −1 hypervisor, eBPF).

**The honest gap:** they optimized for minimalism and speed; we optimized for measurement integrity and teaching clarity. Our models are tiny (260K params, float32, single-core) and our default data is synthetic. Their stack is far more advanced in raw capability. The right move is **not to clone them** — it is to **port their techniques into our unique measurement-first architecture**, so we end up with something neither project is today: a *verifiable* bare-metal AI platform that runs a real 0.6B model with multi-core INT8 inference and publishes proof for every performance claim.

---

# PART 1 — What we have actually done (verified today)

## 1.1 Execution results

| Step | Command | Verified outcome |
|---|---|---|
| Toolchain | `scripts/build.ps1` | Docker image `ai-os-lab:toolchain` (743 MB) built |
| Build | `make all` | `kernel.elf` 76,680 B · `ai-os-lab.iso` 5,709,824 B · `host-bench` 35,376 B |
| Tests | `make test` | 5 C suites + 13 Python tests — **all passed**; scalar/avx2/fma worst diff `0/500`, argmax mismatches `0/10` |
| Benchmark | `make bench` | QEMU 26.8 s, 96-line serial log, `@@BENCH` block present, dashboard regenerated (1/10, 10% on synthetic data) |
| Factorial | `make dispatch-csv` | scalar p50 26,990 ns / avx2 12,325 ns / fma 13,302 ns, three real CSV cells |
| Probe | `make probe` | default CPU: no AVX advertised |
| Probe max | `make probe-max` | **CPUID advertises AVX2/FMA but they run 3.25×/20.64× slower than scalar**, diff ~0.000015 |
| Live OS | `make run` | 8/8 stages READY, scalar selected, shell `status`/`predict`/`ask`/`shutdown` worked |

## 1.2 What we built

- **Unikernel**: GRUB Multiboot2 → 64-bit long mode → ring 0, single address space, no libc/scheduler/syscalls/filesystem. Weights zero-copy from GRUB modules.
- **Three AI workloads**: 784→128→10 MLP (benchmark workhorse), a 42-token char RNN (`ask`), and a llama2.c-style TinyStories Transformer (RMSNorm, RoPE, GQA, SwiGLU, KV cache, greedy decode) with framebuffer + PS/2 UI.
- **AEGIS-X dispatch engine**: CPUID eligibility → AVX-state enablement → scalar correctness gate (`500e-6`) → timing (best of batches) → selection, with full evidence serialized to the `@@BENCH` block and dashboard.
- **Scientific apparatus**: matched native baseline from the same engine source, `@@BENCH` transcript contract, `make_report.py` (validates and refuses to invent numbers), static CDN-free dashboard, and a dedicated probe kernel.

## 1.3 What we have NOT done (honest inventory)

| Capability | Our status | `llm.asm` status |
|---|---|---|
| Model scale | TinyStories-260K, float32 | Qwen3-0.6B, Q8_0 INT8 |
| Quantization | none | INT8×INT8 AVX2+F16C, FP16 block scales |
| Decode speed | single-core, low tok/s | 126.8 tok/s @ 40T, 134.9 tok/s bare-metal KVM |
| Parallelism | single CPU | SMP INIT-SIPI-SIPI, up to 32 vCPU, lock-free barriers |
| Tokenizer | greedy longest-match | full BPE, 524K-slot hash table, 100% HF parity |
| Sampling | greedy only | temperature/top-p, seeded, `<think>` mode |
| Context | 128 tokens | 2048 tokens, persistent multi-turn KV cache |
| Training | offline PyTorch | on-target from-scratch trainer, 27,662 tok/s |
| Verification | kernel-vs-scalar gate, artifact validation | PyTorch parity: 64/64 tokens, cosine 0.99965, grad cosine 1.0000000000 |
| Deployment | BIOS ISO | BIOS+UEFI hybrid ISO, diskless Proxmox VM |
| Ring −1 / eBPF | none | SVM hypervisor + eBPF LSM |
| Kernel size | ~76 KB ELF | 15 KB inference / 25 KB OS / 33 KB trainer |

**One real bug found:** piped input too early drops the first keystroke (`help`→`elp`, `shutdown`→`hutdown`) — a keyboard/serial readiness race, now item #1 in the fix list.

---

# PART 2 — What `llm.asm` actually does (source-level)

## 2.1 Phase 1 — Qwen3-0.6B inference in 15 KB

Pure NASM static ELF (15,064 B stripped). Full Qwen3 architecture: GQA (16Q/8KV, head_dim 128), **per-head QK-Norm**, split-half NeoX RoPE (θ=1e6), SwiGLU, tied embeddings. Built-in **BPE tokenizer in assembly** (524,288-slot Fibonacci-hashed merge table, 151,387 merges, 100% token-exact vs HuggingFace), UTF-8 prompts (English/Cyrillic/code), Qwen3 chat template with `--think`.

The speed comes from `FAST_Q8=1`: **INT8×INT8 AVX2+F16C** matmul (`vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd`, 128 B blocks with monotonic next-row prefetch), `.asmbin` v2 FP16 block scales via `vcvtph2ps`, **contiguous head-major KV cache**, parallel GQA, and a zero-libc `clone()`+`futex()` spin-then-futex thread pool (0% idle CPU in chat). Weight file is 613.66 MiB, 64-byte-aligned and `mmap()`-able, vs 1.40 GiB BF16.

Verification is rigorous: per-kernel numerical error tables (e.g. `rmsnorm_avx2` max abs `2.06e-7`, `matmul_q8_0` max abs `9.5e-7`), and end-to-end **64/64 greedy token parity** with PyTorch FP32 (cosine 0.99965) plus a `FAST_Q8=0` mode that is nearly exact (max diff 1.53e-5, cosine 1.000000000). Output is bit-identical across 1–40 threads.

## 2.2 Phase 2 — 25 KB bare-metal OS

A Multiboot 1 kernel (25,404 B) that boots in **74–94 ms** to an interactive `asm-llm>` multi-turn chat. It parses ACPI RSDP→RSDT/XSDT→MADT, wakes APs with INIT-SIPI-SIPI via a 16→32→64-bit trampoline at `0x8000`, enables AVX2/FMA/XCR0=7 on every core, and dispatches matmul and GQA with a lock-free cache-line-isolated spin barrier. Identity-maps 0–4 GiB with 2 MiB huge pages (Local APIC range marked uncachable), binds the model zero-copy, and carves a 449 MiB KV arena from the largest usable memory region.

Results: **134.9 tok/s at 16 vCPUs** (23.7 at 1), 55.4 tok/s on a diskless Proxmox VM, 100% token/byte parity with Phase 1 across 1–32 vCPUs, and `/bench`, `/reboot`, `/halt`, `/think`, multi-turn persistent KV cache with live `ctx=X/2048`.

## 2.3 Phase 3 — 33 KB from-scratch trainer

Modern FP32 Transformer with analytical backward pass and decoupled AdamW, hand-written `6×16` AVX2+FMA SGEMM (12 YMM accumulators, no stack traffic in the k-loop), verified against PyTorch across **all 21 parameter tensors** (worst max_abs_diff `3.35e-8`, min cosine `1.0000000000`), bit-exact across 1–24 threads, **27,662 train tok/s**, and a flicker-free 80×24 Braille TUI rendering loss curves in a single buffered `write()`.

## 2.4 Phases 4 & 5 — ring −1 and eBPF

- **Phase 4** (75 KB): ring −1 SVM hypervisor that uses MiniCPM5-2B to live-patch Linux kernel crashes — 97.54% pass@1, 0% dangerous.
- **Phase 5** (21 KB): Linux 6.12 eBPF LSM with an INT8 RNN, 5.65 µs median hook, 0 floats, 500/500 0-LSB parity, atomic hot-swap.

---

# PART 3 — The real gap, and the combined strategy

## 3.1 What we should borrow (and why)

| Their technique | Why it matters to us | Concrete port |
|---|---|---|
| **INT8 Q8_0 + FP16 block scales** | 4× smaller weights, several-fold faster matvec; makes 0.6B feasible as a GRUB module | New `ai_model_q8_t` + `vpmaddubsw`/`vpmaddwd` kernel TU, gated by the same dispatch policy |
| **Zero-libc thread pool (`clone`+`futex`)** | bare-metal SMP is our biggest missing capability | APIC trampoline + per-core stacks + lock-free work barrier |
| **Full BPE tokenizer** | required for any modern model to produce sensible text | Replace greedy longest-match with a merge-rank table (start small, e.g. 32K vocab) |
| **Head-major contiguous KV cache + parallel GQA** | the main decode speed lever | Restructure `llm_runtime.c` KV layout; shard heads across cores |
| **PyTorch parity harness** | our dispatch gate proves kernel equivalence, but not model equivalence | Golden logits/token test for the Transformer over many prompts, published like their 64/64 |
| **Hard numerics tables** | our docs quote probe ratios but have no per-kernel error table | Publish an error table for our scalar/AVX2/FMA kernels |
| **BIOS+UEFI hybrid ISO, diskless Proxmox** | broader deployment proof | Add GRUB EFI image; document a 0-disk VM run |
| **On-target trainer + TUI** | turns the unikernel from inference-only into a full AI machine | Extend our MLP backward path to mini-GPT, checkpoint as a module |
| **Braille/live TUI** | UX parity and a good demo | Port an 80×24 subpixel loss/metrics display to `ui.c` |

## 3.2 What we must NOT copy

- **"Zero C at any cost."** Our C-with-ISA-isolated-TUs design is auditable, compiles with `-Werror`, and lets the shared engine stay YMM-free. Hand-written assembly across 100k lines would hurt maintainability for a teaching/measurement project. Keep C.
- **Claiming speedups from emulated environments.** Their numbers are on real EPYC hardware with KVM; ours are on QEMU TCG. We must keep `comparable: false` and add a KVM path before any speed claim.
- **Append-only KV chat template deviation.** Their own README flags that `<think>` blocks persist in history; we should design context reset correctly from the start.

## 3.3 Why the combination is uniquely valuable

`llm.asm` proves **fast**. We can prove **why** — with a correctness gate, a factorial CSV, and a report that refuses to fabricate data. A platform that runs Qwen3-0.6B on multiple cores in INT8 *and* publishes parity plus measured-dispatch evidence would be stronger than either project alone. That is the north star.

---

# PART 4 — Advanced roadmap (concrete, ordered)

## Phase 0 — Correctness & credibility (hours)
1. Fix the dropped-first-key race; add a scripted-input regression that pipes `help\nshutdown\n` immediately.
2. Train real artifacts with `make train` and make them the default; keep synthetic fixtures explicitly behind `make demo`.
3. Reconcile doc drift (`BENCH_PASSES` location, framebuffer tag order, CPU-model mismatch).
4. Add `make selftest` (build + all tests + scripted shell smoke).

## Phase 1 — Numerical rigor (days)
5. Add a per-kernel error table (`rmsnorm`, `exp`, `sin/cos`, matvec) with target thresholds, mirroring their `test_math.py`.
6. Add a PyTorch **parity suite for the Transformer**: golden logits + 64-token greedy match over 5 prompts (English, arithmetic, code, UTF-8, reasoning).
7. Add a KVM benchmark path (`make bench-kvm`) and publish both TCG and KVM numbers with explicit comparability flags.

## Phase 2 — Quantization & dispatch (days–1 week)
8. Implement Q8_0 INT8 weights with FP16 block scales for the MLP; add AVX2 `vpmaddubsw`/`vpmaddwd` kernel TU.
9. Extend `ai_dispatch()` so the **same measured, gated policy** selects the INT8 kernel (correctness gate vs the FP32 scalar reference, tolerance derived from quantization error).
10. Add `int8` as a new AEGIS-X factorial cell (fp32-scalar, fp32-avx2, fp32-fma, int8-avx2).

## Phase 3 — SMP & Transformer speed (1–2 weeks)
11. APIC/SMP boot: parse MADT, trampoline, per-core stacks, lock-free barrier; start with matvec sharding for the MLP.
12. Restructure KV cache to head-major contiguous layout; parallel GQA across cores.
13. Extend dispatch timing to Transformer matvec shapes so SIMD selection covers the real workload.

## Phase 4 — A real model (1–2 weeks)
14. Package **Qwen3-0.6B Q8_0** as a GRUB module with a versioned, checksummed format like `.asmbin` (we can keep our `LLM1` magic + FNV-1a).
15. Replace greedy tokenizer with **merge-rank BPE** (hash table, ~32K–151K vocab).
16. Add temperature/top-p/seed, persistent multi-turn KV, context 512–2048 with reset semantics.

## Phase 5 — Full AI machine (weeks)
17. On-target from-scratch trainer (forward+backward+AdamW) in the unikernel; checkpoint as module; Braille-style live TUI in `ui.c`.
18. BIOS+UEFI hybrid ISO; diskless Proxmox/ KVM deployment guide.
19. Research-only: ring −1 hypervisor and in-kernel extension verifier, behind explicit safety gates.

---

## North-star metric

> Boot a diskless VM in <100 ms, run Qwen3-0.6B Q8_0 at >50 tok/s on 8 cores, match PyTorch greedy output 64/64 tokens, and publish an AEGIS-X CSV proving which kernel ran and why — with `comparable` truthfully set for every environment.

Everything in the roadmap above ladders up to that sentence.

---

## Sources

- Our verified run logs and artifacts from 2026-11-30 (`build/`, `dashboard/data/results.json`, `docs/PROJECT_REPORT.md`).
- `alesha-pro/llm.asm` README and phase READMEs (source-level detail quoted above): [repo](https://github.com/alesha-pro/llm.asm), [phase 1](https://github.com/alesha-pro/llm.asm/blob/main/01-qwen3-inference/README.md), [phase 2](https://github.com/alesha-pro/llm.asm/blob/main/02-baremetal-os/README.md), [phase 3](https://github.com/alesha-pro/llm.asm/blob/main/03-minigpt-train/README.md).
