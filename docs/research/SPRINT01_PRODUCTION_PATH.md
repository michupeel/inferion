# Sprint 01 — Production Path Verification

Status: **COMPLETE — BLOCKER FOUND**. The tail-refresh experiment is not on the
production path and cannot be A/B tested as compiled.

This document records the evidence for every claim below.

---

## 1. The discrepancy is real and total

**VERIFIED.** The six modified q4lite files are **not used by the verified
production executable.** The experiment and the baseline are two disjoint
programs that merely share a repository.

### The two build targets are different programs

| | Production baseline | MTP tail-refresh experiment |
|---|---|---|
| Executable | `build-recovery/qwen4-gguf-v19.50/strata-qwen4-gguf/strata.exe` | `build-recovery/mtp-tail-refresh/strata-q4lite/strata-q4-lite.exe` |
| CMake entry | `cmake/StrataQwen4Gguf.cmake` | `cmake/StrataQ4Lite.cmake` |
| ExternalProject SOURCE_DIR | `<Strata>/engine` | `<Strata>/engine/src/q4lite` |
| Build target | `strata` | `strata-q4-lite` |
| Entry point | `engine/src/program/generate.cpp` | `engine/src/q4lite/q4_main.cpp` |
| Target defined at | `engine/cmake/strata_gpu_engine.cmake:554` | `engine/src/q4lite/CMakeLists.txt:142` |
| Links | `strata_engine strata_prefill strata_spec` | `q4lite_gpu` (static) |
| MTP implementation | `engine/src/core/mtp.cpp` (`strata::core::MtpDrafter`) | `engine/src/q4lite/q4_mtp.cu` (`Q4Mtp`) |
| Speculative decoder | `engine/src/spec/controller.cpp`, `src/core/verify.cpp` | `engine/src/q4lite/q4_spec.cu` |
| CLI | `--spec --mtp --suffix-draft --greedy --stop-eos --pack --native` | `--spec --mtp --model --gen --gpu --chunk` |
| Model input | native pack + GGUF trunk | a single `.strata` GGUF artifact |

### The decisive CMake fact

`cmake/StrataQwen4Gguf.cmake` configures `<Strata>/engine` and builds target
`strata`. A search of the entire engine build for the q4lite sources returns
**nothing**:

```
Select-String -Path engine\CMakeLists.txt -Pattern 'q4_main|q4_mtp|q4_spec|q4_model|src/q4lite'
-> 0 matches
```

The q4lite directory is a **standalone sibling** project. `engine/CMakeLists.txt`
never calls `add_subdirectory(src/q4lite)`, and `engine/src/q4lite/CMakeLists.txt`
is its own `project(strata_q4lite)`. The two are compiled in separate build trees
against different target names.

The production `strata` target is defined at
`engine/cmake/strata_gpu_engine.cmake:554`:

```cmake
add_executable(strata src/program/generate.cpp)
target_link_libraries(strata PRIVATE strata_engine strata_prefill strata_spec ...)
```

and `strata_engine` is defined at `engine/cmake/strata_gpu_engine.cmake:317`:

```cmake
add_library(strata_engine STATIC src/core/layer.cpp src/core/session.cpp ...
    src/core/verify.cpp src/core/mtp.cpp src/core/dflash2.cpp ...)
```

`src/core/mtp.cpp` is the production MTP. `src/q4lite/q4_mtp.cu` is not in any
target that produces `strata.exe`.

### Binary-level confirmation

String search of the two executables (ASCII scan):

| String | production `strata.exe` | `strata-q4-lite.exe` |
|---|---|---|
| `generate.cpp` | 1 | 0 |
| `q4lite` | 0 | 0 |
| `tail_prep` | 0 | 35 |
| `top1_prob` | 0 | 24 |
| `--mtp-tail` | 0 | 2 |
| `MTP tail refresh` | 1 (unrelated: "in-file MTP tail") | 1 |
| `--spec` | 30 | — |

The production executable contains **zero** references to the tail-refresh code.
The single `MTP tail` hit in it is the unrelated pre-existing string
`"blocks with an in-file MTP tail"` from the GGUF reader.

**Conclusion: the 246.52 tok/s baseline and the tail-refresh build share no
code. No comparison between them is meaningful.**
---

## 2. Why the port is not a mechanical transplant

The optimization is not merely "built against the wrong target". The two MTP
implementations have **structurally different draft rounds**, so the q4lite
technique does not transfer as written.

### q4lite: refresh a kept-row window

In `q4_mtp.cu`, `spec_enqueue_wait` runs a `body()` refresh over kept rows, then
`refresh_tail` re-runs `body()` over only the last `I.tail` rows (`I.d_Rtail`).
The rows are an explicit device array, so a tail slice is a natural
sub-selection.

### Production `MtpDrafter`: one round is a K/V catch-up plus a serial chain

`engine/src/core/mtp.cpp`, `MtpDrafter::draft()` does **not** refresh a window of
kept rows. It:

1. Runs `if (!mtp_catchup_all()) T = a + 1;` — it already trims the round to the
   cells up to the last accepted row `a`.
2. Calls `capture_round(T, ...)` which stages `T` input rows via
   `copy_from_mapped_multi` and runs `record_front(T, 0, ...)` — a graph-captured
   **K/V catch-up over T cells**, then `record_rest(row a)` on row `a` only.
3. Runs `max_steps` separate captured **chain step graphs** (`capture_step`),
   each producing one draft token serially.

The production round is therefore `T`-cell K/V catch-up + a serial
autoregressive draft chain. Reducing "the last T kept rows" is **not** the same
operation as reducing the catch-up cell count, and the catch-up is already
reduced by `mtp_catchup_all()`.

Additionally, production `--spec 3` produces a *verify window*, and the drafts
come from the chain — not from re-running a kept-row window. There is no
"kept rows" array in the production path to slice.

**VERIFIED (structure) / HYPOTHESIS (payoff):** a correct production port must
target `record_front`'s catch-up cell count and/or the `max_steps` chain length
in `engine/src/core/mtp.cpp`, gated behind an opt-in flag on `MtpDrafter`, with a
new CLI flag in `engine/src/program/generate.cpp`. The q4lite patch's kernels
(`tail_prep_kernel`, `top1_prob_kernel`, `pack_report_kernel`) have **no
equivalent call sites** in the production path. This is new implementation work,
not a re-point.

---

## 3. Confidence gating is not free when disabled

**VERIFIED.** In the experimental build, disabling confidence gating does **not**
remove its cost, because several parts are unconditional:

- `I.d_conf` is allocated unconditionally in the arena
  (`I.d_conf = reinterpret_cast<float*>(ip + 72)`).
- `spec_prime` unconditionally does `cudaMemcpyAsync(I.d_conf, &one, ...)` — a
  host-to-device copy on **every** prime.
- `pack_report` is called with the confidence pointer unconditionally, and the
  report D2H grew from `16 * sizeof(int)` to `40 * sizeof(int)` — a **2.5x larger
  pinned readback** per round.
- `I.conf_dst = I.d_conf;` is set unconditionally before `body()`, so `top1_prob`
  launches on **every** head pass regardless of `--mtp-tail`.

The `if (conf_dst)` guard inside `body()` is the only gate, and it is permanently
true in this patch. So even `--mtp-tail 0` pays the extra kernel, the extra H2D
copy, and the larger D2H readback.

**Consequence for Task 3:** the intended "tail refresh disabled" control arm is
**not a clean baseline** in this build. It is baseline + unconditional confidence
machinery. Measuring it against production would attribute that overhead to the
experiment.
---

## 4. `--spec 3` versus `--spec 2` is not equivalent between the two engines

**VERIFIED from source. The two engines use `--spec` with different meanings.**

### Production (`engine/src/program/generate.cpp`)

`--spec N` is the **verify window** — how many tokens are proposed per check:

```
--spec N   the MTP drafter's verify window: how many tokens it proposes per check
           (setup writes 4; --suffix-draft lets it grow by 2, up to 8)
```

With `--suffix-draft 0`, the growth block at line 5269 does not fire:

```cpp
if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
    o.mtp_max_t = o.spec;
    o.spec = std::min(o.spec + 2, 8);   // kVerifyMaxT
}
```

So with `--suffix-draft 0`, production `--spec 3` means **a 3-token verify
window**, i.e. up to 2 MTP drafts plus the bonus token. Baseline evidence agrees:
the production log reports `speculation 3087 rounds of 3` and
`accepted per round 0:111 1:846 2:2130` — **three buckets, indices 0..2, max 2
drafts per round**.

### Experimental (`engine/src/q4lite/q4_main.cpp`)

`--spec N` is **K**, the number of drafts, and the window is `K + 1`:

- `q4_main.cpp:164` — `else if (a == "--spec") o.spec = std::atoi(next());`
- `q4_main.cpp:611` — `spec_generate_greedy(..., o.gen, o.spec, ...)`
- `q4_main.cpp:542` — `sc.spec_k = std::min(3, std::max(1, o.spec));` (serve clamps to 3)
- `q4_mtp.hpp` — `// Greedy speculative decoding (K drafts per round, 1 <= K <= 3)`
- `q4_main.cpp:624` — `for (int j = 0; j < o.spec; ++j) printf(" step%d ...", j + 1, ...)`,
  printing `step1..stepK`, confirming `spec` counts **draft steps**, not window rows.

`MtpDrafter::draft()` in production likewise treats `T` as a **window/cell count**
(`T > max_t_` rejected; `max_steps = min(max_t_ - 1, max_drafts_)`), producing
`T - 1` drafts.

### Mapping

| Intent | Production flag | q4lite flag |
|---|---|---|
| 3-token verify window (2 drafts) | `--spec 3` | `--spec 2` |
| 2-token verify window (1 draft) | `--spec 2` | `--spec 1` |

**Passing `--spec 3` to the experimental build requests 3 drafts (a 4-row
window), which is a different speculative width than the production reference.**
Task 3's requirement to keep speculative width identical therefore means the
experimental build must use `--spec 2`, not `--spec 3`.

Note also the experimental patch raised `spec_init`'s guard from `1 <= K <= 3` to
`1 <= K <= 8`, while the serve path still clamps to `std::min(3, ...)`. That
raise is an unrelated behavior change relative to the production reference and
---

## 5. What must happen before a valid A/B

The experiment as compiled cannot be benchmarked against the 246.52 tok/s
baseline. The options are:

1. **Port to the production path (recommended).** Implement tail refresh in
   `engine/src/core/mtp.cpp` against `MtpDrafter::draft`'s catch-up cell count,
   add an opt-in flag in `engine/src/program/generate.cpp`, and rebuild target
   `strata` into a new directory (never overwriting the baseline). This is real
   implementation work per §2, not a recompile.
2. **Benchmark the q4lite pair in isolation.** Compare `strata-q4-lite` at
   `--spec 2 --mtp-tail 0` against `--mtp-tail 1` and `--mtp-tail 2`. This is a
   valid *internal* A/B but says nothing about the 246.52 tok/s production
   number, and it cannot use the production pack/CLI at all.

Either way, the confidence machinery must be made genuinely conditional (§3)
before "disabled" can serve as a control arm.

### T = 3 is not equivalent to baseline

**VERIFIED.** With production width the window holds 3 rows total, so tail 3
would cover the whole window — but only after the port in §2 exists, and only
because the production round is already trimmed by `mtp_catchup_all()`. Treating
T=3 as "baseline" without that verification is unsafe, and it is not safe today.

---

## 6. Evidence index

| Claim | Classification | Evidence |
|---|---|---|
| q4lite files unused by production exe | **VERIFIED** | CMake target graph; 0 string matches in `strata.exe` |
| Different entry points | **VERIFIED** | `generate.cpp` vs `q4_main.cpp`; two CMake files |
| Different MTP implementations | **VERIFIED** | `src/core/mtp.cpp` vs `src/q4lite/q4_mtp.cu` |
| Port is not mechanical | **VERIFIED** (structure) / **HYPOTHESIS** (payoff) | `capture_round`, `record_front`, `mtp_catchup_all` |
| Confidence overhead when disabled | **VERIFIED** | Unconditional `d_conf`, H2D copy, 40-int readback |
| `--spec` semantics differ | **VERIFIED** | Source in both CLIs; baseline log bucket count |
| Tail refresh improves throughput | **NOT TESTED** | No valid GPU run exists |

---

## 7. Benchmark preparation (ready when the port lands)

The production configuration is unchanged and reused verbatim from
`scripts/profiling/profiling-common.ps1:Get-InferionEngineArgs`. Artifact paths
resolve from `Resolve-InferionProfilingPaths`:

| Item | Path |
|---|---|
| Pack | `build-recovery/model-cache/b6655e2d1da0d11e250f/pack` |
| Native trunk | `build-recovery/model-cache/b6655e2d1da0d11e250f/trunk40.gguf` |
| Expert profile | `build-recovery/model-cache/b6655e2d1da0d11e250f/profile.bin` |
| MTP artifact | `build-recovery/model-cache/mtp-qwen4-35b-a3b-iq4_nl` |
| Prompt ids | `build-recovery/long-coding/prompt-ids.txt` (513 tokens + trailing separator) |

The existing harness already runs the baseline and never overwrites the
executable; prefer it over hand-rolled commands:

```powershell
# Stage A smoke (short) then Stage B full, against the production baseline
.\scripts\profiling\run-baseline-profile.ps1 -DeviceId 0 -MaxNew 128 -DryRun
.\scripts\profiling\run-baseline-profile.ps1 -DeviceId 0 -MaxNew 128
.\scripts\profiling\run-baseline-profile.ps1 -DeviceId 0 -MaxNew 8192
```

Do **not** add these four comparisons until §5 is resolved:

1. Original production executable — valid today.
2. Experimental with tail refresh disabled — **not a clean control** (§3).
3. Experimental with tail refresh T=1 — wrong executable path (§1).
4. Experimental with tail refresh T=2 — wrong executable path (§1).
should not be bundled into a width-matched A/B.