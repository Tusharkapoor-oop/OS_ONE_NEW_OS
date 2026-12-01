# The Project, Explained From the Basics

> **Current status (2026-11-30):** this explainer was written when the saved
> report used synthetic smoke data (the "10%" note below). The project has since
> been retrained on real MNIST data — see `docs/IMPLEMENTATION_UPDATE.md`.

*A document for two kinds of readers: a complete beginner, and a technical person who wants the "why" behind the choices.*

---

## How to read this document

| If you are… | Read |
|---|---|
| A student, a manager, or anyone who just wants to understand **what this is and why it matters** | **Part 1** — no jargon, everyday analogies |
| An engineer who wants to know **why we built it this way instead of using something existing** | **Part 2** — the gap, the alternatives, the trade-offs |
| Either | **Part 3** — what we discovered while building it, and **Part 4** — the five things to remember |

---

# PART 1 — For a normal person (no technical background needed)

## 1.1 The one-sentence idea

**We built a computer brain that starts up by itself and does artificial-intelligence thinking directly on the machine's processor, without needing an ordinary operating system like Windows or Linux underneath it.**

That's it. Everything else is detail. Let's unpack it slowly.

## 1.2 A simple analogy: the restaurant kitchen

Imagine a restaurant kitchen.

- A **normal computer** is like a big shared kitchen. Before any chef can cook, the kitchen manager has to: turn on the lights, assign a stove, check who is allowed where, clean up after the previous chef, answer the phone, and coordinate with twenty other chefs cooking twenty other meals. All of that is necessary for a *busy restaurant serving many different orders* — but it is a lot of work if there is only **one dish** being made all day.
- Our project is like a **small, dedicated food truck with one cook and one recipe**. There is no manager, no scheduling, no phone. The cook wakes up, the ingredients are already sitting on the counter, and the cook immediately starts cooking the one dish they are expert at. Nothing gets in the way.

That "one dish, no manager" setup is what engineers call a **unikernel**. It is an operating system so small and specialised that it is basically just the application itself, glued directly to the hardware.

**Why bother?** Because when the *only* thing a machine needs to do is "look at an image and say what digit it is" or "continue a story one word at a time," all the general-purpose kitchen management is wasted effort. Removing it makes the machine start faster, respond more predictably, and use less memory.

## 1.3 What does the project actually *do*?

When you switch on the machine, here is the story in plain language:

1. **A tiny helper (GRUB) turns the machine on and carries the program in.** Think of it as a stagehand who brings the script and the props onto the stage before the actor arrives. The "props" here include the AI's knowledge — a file full of numbers representing what the AI has learned.
2. **Our program takes over and checks itself.** It goes through a checklist of eight steps — like a pilot's pre-flight checklist — and announces "READY" for each one: the text screen works, the memory manager works, the AI files are valid, the clock is working, and so on. If something is wrong, it stops immediately and says exactly what is wrong instead of crashing mysteriously.
3. **It picks the fastest way to do the maths.** The machine can do the same calculation in a few different ways — like adding a column of numbers slowly one at a time, or several at once. Instead of *assuming* which way is fastest, the program **times each way and picks the winner**. This turns out to be surprisingly important (see §3.2).
4. **It does the AI work.** It feeds input (a picture of a handwritten digit, or a prompt) into its little brain and produces an answer — a predicted digit, or the next words of a story.
5. **It reports what happened.** It prints a scoreboard: how accurate it was, how fast each answer was, how much memory it used, and which method won. All of this is collected into a web page you can open in a browser (the "dashboard").
6. **It stays open for you to play with.** After the scoreboard, you get a little prompt where you can type commands such as `help`, `predict 0` (show me what digit picture number 0 is), or `ask hello` (make the text model say something).

On a special version of the machine (the "LLM ISO"), instead of typing into a terminal you get an **on-screen keyboard and text window** that you can use directly in the emulator window — like a tiny chat app that lives inside the operating system itself, not inside a browser.

## 1.4 What "brains" are inside?

There are three AI capabilities in the project:

| Name | Plain-language description |
|---|---|
| **The digit recognizer** | A small brain trained to look at a 28×28 picture of a handwritten number and say "that's a 7." It is the workhorse used for the benchmarks. |
| **The character model** | A tiny, deliberately simple brain that produces text one character at a time. It is a placeholder used to prove the "ask" feature works; it is not a real chatbot. |
| **The storyteller (TinyStories)** | A real, pre-trained language model that writes simple stories. It is the impressive one: it runs fully inside our little operating system and streams words onto the screen as you type a prompt. |

A useful honesty note: the checked-in report was produced using **fake practice data**, not the real digit dataset. So the "10%" score you'll see in the saved report is *not* a measure of how good the digit recognizer is — it just proves the plumbing works. When you train it properly, the same code scores around **98%**. The project is careful to label which is which so nobody is misled.

## 1.5 So why not just use Windows, Linux, or a cloud service?

Because those tools are built for **many different jobs at once**. Using them here is like hiring an entire restaurant staff to make one sandwich.

- **Linux/Windows** spend effort on security boundaries, user accounts, running many programs at once, and general hardware support. That effort is invisible when things go well but it costs time and memory, and it makes response times less predictable.
- **A cloud AI service** would need a network connection, would be slower, would cost money, and would send your data somewhere else.
- **Our approach** has no middleman. The AI sits directly on the processor. That is why it can start almost instantly and why its timing behaviour is clean and repeatable.

## 1.6 Where can I see the results?

Open the file `dashboard/index.html` in a browser (double-click works — no web server needed). It shows the whole story as a visual report: the eight boot steps, a chart of answer times, a comparison between our machine and a normal Linux program, the AI's scorecard, and even the raw log exactly as the machine printed it.

---

# PART 2 — For a technical person

## 2.1 Engineering recap in one paragraph

This is a **freestanding x86-64 unikernel** built with C11 and GAS assembly, booted through GRUB/Multiboot2. It runs a 784→128→10 MLP (`ai.c` + three ISA-isolated kernel TUs) and a llama2.c-style TinyStories Transformer (`llm_runtime.c`) entirely in **ring 0, single address space, no libc, no scheduler, no syscalls, no filesystem**. Model weights arrive as GRUB `module2` blobs and are consumed **zero-copy**. A matched native Linux binary compiles from the *same engine source* and consumes the *same artifacts*. A measured, correctness-gated dispatch policy selects the fastest math kernel; the `@@BENCH_BEGIN`/`@@BENCH_END` transcript contract and a factorial experiment separate environment effects from kernel effects. A static, build-free dashboard renders the captured data.

## 2.2 The existing gap we were trying to close

1. **General-purpose OS overhead is pure friction for a dedicated inference workload.** Ring-3↔ring-0 traps, context switching, VFS, and multi-user policy buy nothing when there is one job. The blueprint (`docs/bluePrint.pdf`) framed the core hypothesis as: strip those layers, compile the AI engine directly into a unikernel, and get near-zero overhead with deterministic latency and minimal RAM.
2. **Capability-only dispatch is empirically wrong.** The common assumption — "if CPUID advertises AVX2, use AVX2" — was measured and *rejected*. Under this project's own QEMU TCG environment, AVX2 was **3.15× slower** and FMA **19.7× slower** than tuned scalar even when `-cpu max` advertised both. A capability-only dispatcher would have made the machine ~3× slower *on its own benchmark*. Nobody in the usual toy-demo space was measuring this.
3. **"Unikernel vs Linux" charts are usually scientifically useless.** They conflate the environment (emulated guest vs silicon host) with the implementation (kernel choice). The AEGIS-X factorial design — forcing scalar/AVX2/FMA on the host while the guest self-reports its dispatch — is what turns an anecdote into evidence.
4. **Most tiny-AI demos quietly depend on a libc, a heap, or a filesystem.** Our constraints (no `malloc` during inference, versioned flat binaries, checksums, zero-copy module loading) make the runtime genuinely freestanding and auditable.
5. **Honest reporting is rare.** The dataset marks `comparable: false` because the guest CPU is emulated and the baseline runs on silicon; the latency ratio is an environment record, not a speedup claim. Emulator-vs-silicon caveats are written into the report, not buried.
6. **A real Transformer with a native UI in ring 0 is uncommon.** Most "bare-metal AI" work stops at a classification demo or uses a host-side Python frontend. This project has a full tokenizer, KV cache, grouped-query attention, SwiGLU, greedy decoder, framebuffer renderer, and PS/2 IRQ1 path in the kernel.

## 2.3 Why not the obvious alternatives?

| Alternative | Why we did not use it for this goal |
|---|---|
| **Linux / Windows** | Excellent general-purpose resource managers, but their scheduler, syscall boundary, and multi-user machinery are exactly the overhead we wanted to remove. They also make tail latency noisier and the memory footprint larger. |
| **Docker / containers** | Still a full host kernel underneath. Useful as a *build environment* (we use it), but not a way to eliminate OS overhead. |
| **Cloud / serverless inference** | Network latency, ongoing cost, external dependency, and data leaves the machine. Defeats the "instant, local, predictable" goal. |
| **RTOS (FreeRTOS, Zephyr)** | Lighter than Linux, but still an abstraction layer with its own scheduler/tick. We wanted literally nothing between the CPU and the math loops. |
| **MicroPython / CircuitPython** | Interpreter and garbage-collection pauses work against deterministic latency; the AI kernels need tight C and explicit memory layouts. |
| **TensorFlow Lite Micro / ONNX Runtime Micro** | General inference frameworks with their own runtime, allocator, and libc assumptions, plus a much larger binary. Our two shapes (MLP and llama2.c) are simple enough to implement directly and verify line by line. |
| **WebAssembly / wasm runtimes** | A runtime is still an interpreter/JIT layer; unnecessary when we control the whole machine. |
| **llama.cpp on a host OS** | Right architecture (llama2.c-style transformer, greedy decoding), wrong execution environment. We ported the *idea* into ring 0 with our own freestanding runtime. |
| **GPU / accelerator inference** | Proprietary firmware and drivers make this infeasible in scope (the blueprint explicitly sets CPU-only guardrails). FMA/AVX2 on the CPU is the practical target. |

**Important nuance:** we are not claiming these technologies are bad. They are the right answer for general computing. The claim is narrower: *for a single, fixed, latency-sensitive inference workload, a specialised unikernel is a legitimate and measurably different design point.* The repository is built to test that claim honestly.

## 2.4 Why we chose each key design

| Choice | Rationale |
|---|---|
| **Multiboot2 + GRUB** | Standard contract: GRUB loads the ELF and named modules into physical RAM. No custom disk-driver code, and module start/end addresses are handed to us directly. |
| **2 MiB huge pages, 1 GiB identity map** | 512 page entries cover 1 GiB, avoiding TLB thrashing during large matrix work (the blueprint's explicit AI optimisation). |
| **Frame-bitmap PMM + 64 KiB bump heap** | Two bitmaps distinguish "reserved" from "actually allocated," so frees are safe; the bump heap has no fragmentation and no free path. |
| **Per-translation-unit ISA flags** | `scalar` gets `-mno-avx`, `avx2` gets `-mavx2`, `fma` gets `-mavx2 -mfma`. The shared engine TU therefore contains **no YMM instruction** and stays safe on AVX-less CPUs. |
| **Correctness gate before timing** | A SIMD candidate is gated against the scalar reference at `500×10⁻⁶`; failures are banned *before* timing, so a fast-but-wrong kernel can never win. |
| **Zero-copy model/tokenizer** | Descriptor tables and scratch buffers live in a static arena; weights are aliased from the GRUB module. No copy, no allocation, no filesystem. |
| **Software math (`rsqrt`, `sin`, `cos`, `exp`, `tanh`, `silu`)** | No libm in freestanding C; fast inverse-square-root and Taylor/Padé approximations keep the Transformer self-contained. |
| **`@@BENCH` block + static `results.js`** | Machine-readable, validated contract; `results.js` (instead of `fetch`) makes the dashboard work from `file://` with no server. |
| **CI: `make test → bench → dispatch-csv → probe`** | Correctness, then end-to-end measurement, then factorial cells, then the policy evidence — the authoritative broad check on every push. |

---

# PART 3 — What we saw while building it

These are real observations and problems encountered, not hypotheticals.

### 3.1 The CPUID trap
The OSXSAVE bit in CPUID reads **0 until the kernel sets CR4.OSXSAVE**. Gating AVX detection on that bit would have disabled SIMD everywhere. The working order is load-bearing: **CPUID static bits → set CR4.OSXSAVE → `xsetbv` with XCR0=0x7 → `xgetbv` read-back → only then execute VEX instructions**. The probe confirmed it; reordering it produces exception 6/13 inside the AVX kernel.

### 3.2 The emulator lied to us (in a useful way)
Under `qemu-system-x86_64 -cpu max`, CPUID happily advertised AVX2 and FMA — and both ran **slower** than scalar (3.15× and 19.7×). This is the single most important empirical finding: it is why dispatch is measured rather than assumed, and why the probe exists as a standalone kernel.

### 3.3 Unaligned loads actually fault
Naively casting weight rows to a 32-byte vector type makes the compiler emit `vmovaps`, which faults on the 4-byte-aligned weights. Using `__builtin_memcpy` for loads produces safe unaligned `vmovups`. A comment in the AVX2 kernel records this.

### 3.4 There is no `libm`, no `printf`, no `malloc`
Everything had to be written by hand: a varargs `serial_printf`, a bit-by-bit unsigned formatter (to avoid hardware division), a fast inverse-square-root with `0x5F3759DF`, Taylor-series `sin`/`cos`/`exp`, a rational `tanh`, and a bump allocator with no free path. This is the real cost — and the real discipline — of `-ffreestanding`.

### 3.5 Malformed inputs must fail loudly
There is no OS to catch a bad pointer. A wrong-sized model or sample file would be a mystery triple fault. The kernel validates magic numbers, exact byte sizes, dimensions, label ranges, pixel ranges, NaN, and module overlap, and calls `kernel_panic()` with a specific message. The host build runs the same validation before QEMU is ever booted.

### 3.6 Calibration needs sanity bounds
A broken PIT reading would silently produce nonsense nanosecond values. `tsc_calibrate()` rejects anything outside **100 MHz–100 GHz** and returns 0, in which case the kernel reports raw cycles instead of fabricated timings.

### 3.7 Timer noise shaped the design
Timing one forward pass under TCG is too noisy. The dispatcher times *batches* of 16 passes so the fenced `rdtsc` overhead is amortised, and the benchmark uses nearest-rank percentiles plus a 16-bucket histogram because **the tail is what a real-time workload has to budget for**.

### 3.8 The anti-elision guard
With `-O3`, a compiler can optimise away a loop whose result is unused. The benchmark sums `ai_argmax` over 64 extra passes into a `checksum` so the measured work cannot be silently removed.

### 3.9 QEMU's exit code is never 0 on success
The kernel exits through the ISA debug-exit port `0xF4`; QEMU reports `(value<<1)|1`, so a clean run is status **33** and a failure is **35**. The launcher translates these and validates the `@@BENCH` markers, so a silent early reset cannot be mistaken for a completed benchmark.

### 3.10 Small documentation/reality mismatches
- The multiboot framebuffer tag in `boot.S` comes *after* the END tag, so it is likely ignored — console fallback is normal; the LLM ISO relies on GRUB's own gfx setup instead.
- `lab-guide.md` points to `BENCH_PASSES` in `include/bench.h`, but it actually lives in `src/kernel.c`.
- The README cites an Intel Core 5 210H for the probe, while the checked-in dataset was captured on an AMD Ryzen 5 5500U. Both are documented rather than silently reconciled.
- Probe ratios are quoted with slight rounding differences across documents (3.15×/19.7× vs ~3.6×/~19.5× vs 3.2×) — all prose variants of the same evidence.

### 3.11 Honesty about accuracy was a design decision
Clean builds auto-generate deterministic synthetic fixtures and *label them as smoke tests*. A captured report showing 10% accuracy is explicitly "not MNIST accuracy." The 98% figure in the quickstart is an illustrative trained run. This prevents the project from accidentally overselling itself.

### 3.12 Windows was a first-class constraint
The supported host is Windows + Docker Desktop. PowerShell wrappers mount the repo into a Debian toolchain container and run as a non-root user; PyTorch is deliberately excluded from the image because training runs on the host. This kept the kernel toolchain reproducible across machines.

---

# PART 4 — If you remember only five things

1. **What it is:** a specialised operating system that runs AI directly on the processor, with no general-purpose OS underneath.
2. **What we do:** boot → validate → time the math methods → pick the best → run inference → report a scoreboard, then open a tiny shell (or an on-screen chat UI).
3. **Why it is different:** it measures instead of assumes; a CPUID-based shortcut would have made it ~3× slower on its own benchmark.
4. **Why not existing tech:** Linux/containers/frameworks are for many jobs; this is one job, so removing the machinery is the point — and the factorial experiment is how we prove it rather than just claim it.
5. **How honest it is:** emulated guest vs silicon host is recorded as *not comparable*, synthetic smoke data is labelled as such, and the raw transcript is shipped with the report.

---

## Mini-glossary (plain word ↔ engineering word)

| Plain word | Engineering term |
|---|---|
| The machine's "built-in helper" that starts programs | Bootloader / GRUB / Multiboot2 |
| The tiny operating system | Unikernel / freestanding kernel |
| The privileged mode where the program runs | Ring 0 |
| The AI's learned numbers | Model weights / float32 tensors |
| Doing several sums at once | SIMD / AVX2 / FMA |
| "Is this feature available?" question | CPUID |
| Picking the winning method by stopwatch | Measured dispatch with a correctness gate |
| The AI's short-term scratch space | Static arena / KV cache |
| Loading data without copying it | Zero-copy GRUB modules |
| The pre-flight checklist | Eight-stage boot transcript |
| The scoreboard | `@@BENCH` result block + dashboard |
| The on-screen chat window | Multiboot2 framebuffer console + PS/2 IRQ1 |
