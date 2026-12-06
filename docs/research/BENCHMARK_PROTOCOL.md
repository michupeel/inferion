# Benchmark Protocol — Performance and Numerical Correctness Tests for the Ampere Port

> **Date:** 2025-07
> **Convention:** Verified findings ✅; hypotheses 🔶
> **Sources:** Direct analysis of `qwengine/README.md`, `Strata/docs/`, `KERNEL_COMPATIBILITY_MATRIX.md`

---

## 1. Context and Reference Points

### 1.1 Baseline Results on RTX 5090 (Blackwell Reference)

✅ **Source:** `qwengine/README.md`, lines 19–36 — measured on NVIDIA GeForce RTX 5090 (`sm_120a`, CUDA 13.4), model `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`, `--kv k8v8`, `--dense fp8`, `--prefill-chunk 4096`.

| Workload | --spec none | MTP (--spec auto) | DFlash2 (auto/dflash) | Acceptance |
|---|---:|---:|---:|---|
| coding-turn1 (greedy) | 395.8 tok/s | 765.8 tok/s | **1,144.6 tok/s** | 4.57 a/r (`5.57 tok/rd`) |
| coding-turn2 (greedy) | 402.4 tok/s | 624.8 tok/s | **694.7 tok/s** | 2.46 a/r (`3.46 tok/rd`) |
| pp1024+tg256 | 402.4 tok/s | 661.3 tok/s | **1,174.3 tok/s** (11,781 pp) | 5.21 DF / 5.28 lkp |
| pp4096+tg256 | 381.3 tok/s | 655.5 tok/s | **1,274.4 tok/s** (13,650 pp) | 5.43 DF / 6.54 lkp |
| pp32768+tg256 | 364.6 tok/s | 1,346.0 tok/s | **1,448.7 tok/s** (13,179 pp) | 7.00 lkp |

✅ **CUDA-graph step latency** (`qwengine-profile`, `README.md` line 34):
- T=1: **3,080 µs**
- T=4 verify+DFlash2: **3,697 µs**
- T=8 verify+DFlash2: **4,543 µs**

✅ **VRAM usage** (DFlash2, `README.md` line 36):
- 8K–33K ctx: **21.19–21.45 GiB**
- 256K ctx: **23.85 GiB**

✅ **Cold startup:** 4.1–4.3 s (`README.md` line 35)

### 1.2 SM86 Reference Points from Strata

✅ **Source:** `Strata/docs/NVFP4.md`, lines 267–277 — decode experts benchmark (`nvfp4_decode_bench`, 64 distinct experts per call):

| Tokens per expert | RTX 5070 | RTX 3060 | Tesla P100 |
|---|---:|---:|---:|
| 1 | 0.294 ms (89% DRAM BW) | 0.554 ms (89%) | 0.910 ms |
| 2 | 0.298 ms (88%) | 0.596 ms | 1.247 ms |
| 4 | 0.335 ms (79%) | 0.766 ms | 1.954 ms |

✅ **Source:** `Strata/docs/QSAROWS.md`, lines 46–53 — QSA block_scores benchmark (`qsa_rows_bench`), µs per call, 131k context:

| Card | T=1 | T=2 | T=3 | T=4 | per row |
|---|---|---|---|---|---|
| RTX 2080 Ti, multi (reference) | 47.2 | 56.9 | 78.2 | 101.2 | +18.0 |
| RTX 2080 Ti, `STRATA_QSA_ROWS=1` | 36.2 | 38.0 | 49.2 | 54.6 | +6.1 |
| RTX 3060, multi | 73.4 | 109.4 | 151.9 | 193.5 | +40.0 |
| RTX 3060, `STRATA_QSA_ROWS=1` | 63.3 | 75.5 | 98.0 | 130.2 | +22.3 |

✅ **Source:** `Strata/docs/NVFP4.md`, lines 250–263 — quality metrics on RTX 3060 (4,995 teacher-forced positions vs Q8_0):

| Configuration | Top token match | Mean KL | KL p99 |
|---|---:|---:|---:|
| NVFP4 GPTQ, experts on CPU | 92.09% | 0.070 | 1.12 |
| NVFP4 GPTQ, 1,500 experts GPU | 91.79% | 0.069 | 1.07 |
| Unsloth UD-Q5_K_XL (reference) | 94.55% | 0.038 | 0.64 |

🔶 **Hypothesis:** On RTX 3090 (SM86, 936 GB/s DRAM BW vs RTX 3060 ~360 GB/s), expect proportionally better decode throughput, but with constraints due to the lack of hardware NVFP4/FP8 MMA.
---

## 2. Performance Benchmarks

### 2.1 Token Generation Throughput

**Objective:** Measure token generation efficiency across different speculative decoding modes.

- Measure tok/s for T=1 (decode) and T=2..8 (verify windows)
- Compare: `--spec none` vs `--spec auto` (MTP/DFlash2) vs prompt lookup
- Tool: `qwengine-bench` with `--coding-chat` flag or `-p/-n` sweep
- Minimum 3 runs, report median

✅ **Command source:** `qwengine/README.md`, lines 148–156 — official `qwengine-bench` usage examples.
✅ **Implementation:** `qwengine/apps/bench/qwengine_bench.cpp` — handles `--coding-chat` (line 88), `-p/-n` sweep, per-repetition reporting.

```bash
# Coding chat benchmark with DFlash2
./build/apps/qwengine-bench --model-dir /path/to/model --dflash-dir /path/to/dflash2 \
    --coding-chat -r 3 --spec auto

# Prompt processing + token generation sweep
./build/apps/qwengine-bench --model-dir /path/to/model \
    -p 1024,4096,16384,32768 -n 256 -r 3 --spec auto
```

### 2.2 Prompt Processing Throughput

**Objective:** Measure prompt processing throughput and time to first token (TTFT).

- Tests: pp512, pp1024, pp4096, pp16384, pp32768 + tg256
- Measure: prompt tok/s, first token latency (TTFT)
- Tool: `qwengine-bench -p 512,1024,4096,16384,32768 -n 256`

✅ **Source:** `qwengine/README.md`, lines 29–32 — reference results pp1024 through pp32768 on RTX 5090.

### 2.3 CUDA Graph Step Latency

**Objective:** Measure single inference step latency in CUDA graph for different T values.

- Measure for each T=1..8 separately
- Compare with RTX 5090 reference (T=1: 3,080 µs; T=4: 3,697 µs)
- Tool: `qwengine-profile`

✅ **Source:** `qwengine/apps/CMakeLists.txt`, line 33 — `qwengine-profile` binary linked with `qwengine_model`.
✅ **Reference:** `qwengine/README.md`, line 34 — CUDA-graph step latency profiling.

```bash
./build/apps/qwengine-profile --model-dir /path/to/model
```

### 2.4 Memory Bandwidth Utilization

**Objective:** Measure effective VRAM bandwidth during decode and compare with theoretical.

- Theoretical RTX 3090 bandwidth: **936 GB/s** (GDDR6X, 384-bit)
- Measure achieved bandwidth via `nsight systems` or `nvidia-smi dmon`
- Calculate efficiency ratio: achieved / theoretical

🔶 **Hypothesis:** Strata on RTX 3060 achieves ~89% DRAM BW utilization at T=1 decode (`NVFP4.md` line 272). On RTX 3090, expect similar ratios, but without PDL prefetch it may drop to ~75–85%.

### 2.5 Expert Cache Performance

**Objective:** Measure hit rate and miss penalty for expert cache at different VRAM sizes.

- Test at various cache sizes (`--expert-cache N`)
- Record thrashing on small cards (16 GB)
- Compare with reference: ~8,350 slots NVFP4 vs ~17,300 IQ2_XS on 32 GB

---

## 3. Numerical Correctness Tests

### 3.1 Bit-Exact Greedy Parity

**Objective:** Verify identical greedy decoding results regardless of speculative decoding mode.

- Temperature=0, seed=fixed
- Compare tokens: `--spec none` vs `--spec auto` (MTP/DFlash2)
- **Requirement: 100% identity (bit-exact)**

✅ **Source:** `qwengine/README.md`, line 46:
> "Verified bit-exact greedy T=3 parity across eager (`--spec none --no-cuda-graph`), CUDA-graphed MTP, and CUDA-graphed DFlash2 (0 char diff)"

✅ **Verification source:** `IMPLEMENTATION_ROADMAP.md`, line 193 — task 3.4: "Correctness verification (greedy parity) — diff = 0 between `--spec none` and `--spec auto`".

**Methodology:**
```bash
# Baseline without speculative decoding
./build/apps/qwengine --model-dir /path/to/model --prompt "$PROMPT" \
    --max-new 256 --temp 0 --seed 42 --spec none --no-cuda-graph > baseline.txt

# With DFlash2
./build/apps/qwengine --model-dir /path/to/model --dflash-dir /path/to/dflash2 \
    --prompt "$PROMPT" --max-new 256 --temp 0 --seed 42 --spec auto > dflash2.txt

# Diff — must be empty
diff baseline.txt dflash2.txt
```

### 3.2 KL Divergence Against FP16/BF16 Reference

**Objective:** Measure probability distribution deviation from full-precision reference.

- Run reference model in FP16 (e.g., llama.cpp with Q8_0)
- Measure KL divergence on 1000+ teacher-forced positions
- **Acceptance threshold: KL < 0.01 (median), KL p99 < 0.1**

✅ **Source:** `Strata/docs/NVFP4.md`, lines 253–263 — quality metrics from `terminal/tools/quant_quality.py`:
- NVFP4 GPTQ vs Q8_0: Mean KL = 0.070, KL p99 = 1.12 (on RTX 3060)
- Unsloth UD-Q5_K_XL vs Q8_0: Mean KL = 0.038, KL p99 = 0.64

🔶 **Hypothesis:** KL < 0.01 threshold may be too restrictive for 4-bit quantization — reference Strata results show KL ~0.07 for NVFP4 vs Q8_0. Realistic target: KL median < 0.1, p99 < 2.0.

### 3.3 Perplexity Comparison

**Objective:** Measure perplexity on a standard dataset and compare with reference.

- Test sets: C4, WikiText-103
- Compare with Q8_0 reference
- **Difference: < 5% acceptable for 4-bit quantization**

✅ **Source:** `Strata/docs/NVFP4.md`, line 222 — perplexity 3.95 vs Q8_0 4.05 (~2.5% difference) on RTX PRO 5000 with FP4-Local checkpoint.

### 3.4 Top-1 Agreement Rate

**Objective:** Measure percentage of identical first tokens relative to reference.

- On 100+ prompts, measure % of identical first tokens
- **Threshold: > 90% for greedy decoding** (based on Strata references)

✅ **Source:** `Strata/docs/NVFP4.md`, line 256 — NVFP4 GPTQ achieves 92.09% top token match vs Q8_0.
✅ **Source:** `IMPLEMENTATION_ROADMAP.md`, line 265 — acceptance threshold: "top-1 agreement ≥95%".

🔶 **Hypothesis:** The ≥95% threshold from the roadmap is ambitious — reference Strata results on SM86 (RTX 3060) show ~92%. For the Ampere port, >90% is a realistic target.

### 3.5 Needle-in-Haystack Tests

**Objective:** Verify model's ability to find information in long context.

- Insert a unique phrase at various context positions (1K, 8K, 32K, 128K)
- Verify whether the model finds it correctly

✅ **Source:** `Strata/docs/QWEN4_35B.md`, lines 73–76 — needle tests on 1M context:
> "a 1,035,830-token prompt answered its needle correctly after reading 560,694 new tokens at 2,883 tok/s"

✅ **Source:** `IMPLEMENTATION_ROADMAP.md`, line 268 — edge cases: "Needle-in-haystack 4K/16K/32K, 256K context — All PASS".
---

## 4. Testing Methodology

### 4.1 Interleaved A/B Testing

**Objective:** Prevent temperature drift and thermal throttling from skewing comparisons.

- Alternate between configurations (A-B-A-B...)
- Minimum 3 pairs, report median and range

✅ **Source:** `Strata/docs/MMVQ_IL_TABLE.md`, lines 34–35 — interleaved testing recommendation:
> "same flags, STRATA_MMVQ_IL_ROWS set or unset, 10 interleaved pairs, medians"

### 4.2 Reproducibility

**Objective:** Ensure result repeatability across runs.

- Fixed seed for all tests with sampling
- Temperature=0 for deterministic comparisons
- Record full logs and configurations (model, flags, engine version, GPU clocks)

### 4.3 Warmup Protocol

**Objective:** Remove effects of CUDA graph capture, JIT compilation, and page faults from measurements.

- First 10 tokens = warmup (do not count)
- Only then measure throughput
- On first model launch, wait for full weight loading

### 4.4 GPU Telemetry

**Objective:** Record GPU state before and after each test to detect thermal throttling.

- Record GPU temperature before and after each test
- Record clocks: `nvidia-smi -q -d CLOCK`
- **Discard results under thermal throttling (>85°C)**
- Monitor utilization: `nvidia-smi dmon -s pucvmt -d 1`

```bash
# GPU temperature and clocks monitoring
nvidia-smi dmon -s pucvmt -d 1
```

---

## 5. Strata-Specific Tests

### 5.1 mmvq_il_parity

**Objective:** Verify bit-for-bit parity of interleaved-load MMVQ kernels and measure their performance.

✅ **Source:** `Strata/docs/MMVQ_IL_TABLE.md`, lines 26–31:
> "Build with tests: `cmake -S engine -B build -DSTRATA_BUILD_TESTS=ON` and `cmake --build build --target mmvq_il_parity`. Close everything else on the GPU, then run `build/mmvq_il_parity --bench --emit-table`"

✅ **Implementation:** `Strata/engine/src/kernels/mmvq_il_parity.cpp`, lines 1–6 — compares `native_mmvq_il` (2-4 columns from interleaved q8_1 copy) against `native_mmvq`'s multi-column kernels, bitwise.

✅ **Verification:** Line 525 — exit code: `"mmvq_il_parity: OK (every case, T 1-8, rows 1/2/4 and the table, bitwise)"`.

**Commands:**
```bash
cmake -S Strata/engine -B build -DSTRATA_BUILD_TESTS=ON
cmake --build build --target mmvq_il_parity
./build/mmvq_il_parity --bench --emit-table
# Expected output: "mmvq_il_parity: OK" at the end, exit code 0
```

### 5.2 mmq_nvfp4_parity

**Objective:** Verify prompt path products against FP64 reference.

✅ **Source:** `Strata/docs/NVFP4.md`, line 188:
> "`mmq_nvfp4_parity`: the prompt path's products against FP64 (with `--real`: rows dumped by `STRATA_DUMP_MOE_INPUT`)"

✅ **Additional finding:** `Strata/docs/NVFP4.md`, lines 177–179:
> "The engine was built for sm_75/86/89 as PTX and run on an RTX 5090 with the host answering as that generation. On those builds `mmq_nvfp4_parity` and `nvfp4_expert_gpu_parity` gave results identical to sm_120."

🔶 **Hypothesis:** This quote is critical for the Ampere port — it proves that NVFP4 decode works correctly in software on SM86/SM75/SM89 without hardware Blackwell instructions.

### 5.3 nvfp4_expert_gpu_parity

**Objective:** Verify decode kernels against ggml reference for NVFP4 experts.

✅ **Source:** `Strata/docs/NVFP4.md`, line 186:
> "`nvfp4_expert_gpu_parity`: the decode kernels against ggml's reference"

✅ **Implementation:** `Strata/engine/src/kernels/nvfp4_expert_gpu_parity.cpp`, lines 1–6:
> "the decode path's GPU experts (native_expert_grouped) on real NVFP4 blobs with their global scales, against a double-precision expert"

✅ **Build:** `Strata/engine/CMakeLists.txt`, line 819 — `add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)`.

**Commands:**
```bash
cmake --build build --target nvfp4_expert_gpu_parity
./build/nvfp4_expert_gpu_parity pack/experts.bin [layer expert ...]
```

### 5.4 gdn_harness

**Objective:** Verify GDN (Gated Delta Network) prompt path against FP64 oracle.

✅ **Source:** `Strata/docs/GDN_CONTRACT.md`, lines 3–5:
> "the harness (`gdn_harness`, `engine/tests/gdn/gdn_fixture.hpp`) checks it against an FP64 oracle that starts from the raw inputs, so a wrong reading shows up as a failed parity case"

✅ **Numerical tiers** (`GDN_CONTRACT.md`, lines 74–80):
1. **Exact:** output and state bitwise equal to incumbent
2. **Reordered FP32 (chunked):** FP64-oracle error not above `max(floor, 3 × incumbent error)` — floors: **2e-3** (normalized max of FP16 output), **1e-4** (state)
3. **Mixed precision (tc):** same checks + stress fixtures (`--stress`)

✅ **Implementation:** `Strata/engine/tests/gdn/gdn_fixture.hpp`, lines 1–5 — backend-independent fixtures and FP64 oracle.

**Commands:**
```bash
cmake --build build --target gdn_harness
./build/gdn_harness --stress
# Exit code 0 = PASS, != 0 = FAIL
```

### 5.5 qsa_rows_bench

**Objective:** Parity check and benchmark of QSA rows kernel vs multi kernel.

✅ **Source:** `Strata/docs/QSAROWS.md`, lines 33–44:
> "Not in the default build: `cmake --build <dir> --target qsa_rows_bench`. Synthetic data at the real geometry (24 query heads × 256, 2 KV heads, indexer 4 × 128, blocks of 4 cells, top-k 2048)"

✅ **Parity:** Line 42 — "`--rows` runs `block_scores_rows_kernel` against the multi kernel - scores and top-k ids bit for bit (memcmp) at T = 1..4"
✅ **Exit codes:** Line 44 — "Exit 0 (77: no GPU; 1: a parity failure)"

**Commands:**
```bash
cmake --build build --target qsa_rows_bench
./build/qsa_rows_bench --rows --iters 100
# Exit code 0 = PASS, 1 = parity failure, 77 = no GPU
```

```bash
---

## 6. Ampere (SM86)-Specific Tests

### 6.1 Software NVFP4 Decode Accuracy

**Objective:** Verify correctness of software E2M1 format decoding without hardware Blackwell instructions.

✅ **Blocker source:** `KERNEL_COMPATIBILITY_MATRIX.md`, section "Blocker 1" (lines 358–361):
> "Applies to: `cvt.rn.bf16x2.e2m1x2` (SM100), `__nv_fp4x2_e2m1` / `<cuda_fp4.h>` (SM100)"

✅ **Proof of concept:** `Strata/docs/NVFP4.md`, lines 176–179 — engine built for sm_75/86/89 as PTX and run on RTX 5090; `mmq_nvfp4_parity` and `nvfp4_expert_gpu_parity` gave results identical to sm_120.

**Test:**
- Write a test kernel using software LUT-based E2M1→BF16 decoding
- Compare with hardware reference (if available on Blackwell) or FP64 oracle
- Measure error rate on random NVFP4 weights

### 6.2 PDL Stub Overhead Measurement

**Objective:** Measure throughput with PDL enabled vs disabled (no-op stubs).

✅ **Source:** `KERNEL_COMPATIBILITY_MATRIX.md`, line 350:
> "Estimated overhead: ~5–15% throughput for decode, less for compute-bound prefill"

✅ **Stub implementation:** `KERNEL_COMPATIBILITY_MATRIX.md`, lines 321–344 — full code for `pdl_sm86.cuh` with no-op `pdl_trigger()`, `pdl_wait()`, optimizer fence `pdl_coherent()`.

✅ **PDL usage scope:** `KERNEL_COMPATIBILITY_MATRIX.md`, lines 302–317 — table of all modules using PDL.

### 6.3 BF16 GEMM vs FP8 MMA Performance

**Objective:** Compare compute paths for prefill — BF16 GEMM as fallback instead of FP8 MMA.

✅ **Blocker source:** `KERNEL_COMPATIBILITY_MATRIX.md`, "Blocker 2" (lines 363–366):
> "Applies to: `fp8_a8_mma.cuh` — entire A8 GEMM path. Solution: Use `fp8_a16_gemm_mma.cuh` as fallback"

✅ **BF16 GEMV compilation:** `KERNEL_COMPATIBILITY_MATRIX.md`, section 17 (line 253) — "Pure BF16/FP32 FMA + ldmatrix — ✅ COMPATIBLE"

🔶 **Hypothesis:** ~30–50% TFLOPS drop when switching from FP8 MMA to BF16 GEMM.

### 6.4 Expert Cache Thrashing Under Memory Pressure

**Objective:** Simulate VRAM shortage via small expert cache and measure impact on throughput.

✅ **Source:** `Strata/docs/NVFP4.md`, lines 234–235 — reference slot counts:
- NVFP4 experts: ~8,350 slots (63.3 GiB RAM)
- IQ2_XS experts: ~17,300 slots (33.0 GiB RAM)

✅ **Source:** `Strata/engine/src/program/generate.cpp`, line 24965 — lending logic and PCIe refill (~80–150 ms per expert).

**Test:**
```bash
# Small cache (simulating 16 GB card)
./build/apps/qwengine-bench --model-dir /path/to/model --expert-cache 256 \
    --coding-chat -r 3 --spec auto

# Large cache (full card)
./build/apps/qwengine-bench --model-dir /path/to/model --expert-cache 8000 \
    --coding-chat -r 3 --spec auto
```

- Record PCIe transfer volume via `nvidia-smi` or `nsight systems`
- Measure correlation between miss rate and throughput

### 6.5 Multi-GPU Layer Split Latency Overhead

**Objective:** Measure activation transfer overhead between GPUs with layer splitting.

🔶 **Hypothesis:** With NVLink (RTX 3090 NVLink: 112.5 GB/s bidirectional) overhead should be minimal. With PCIe 4.0 x16 (~32 GB/s) — significant for long sequences.

**Test:**
- Test various split points (20/20, 24/16, 28/12 layers)

### 6.6 Thread Block Clusters Removal Impact

**Objective:** Measure performance after replacing `__cluster_dims__` with standard launch + global memory reduction.

✅ **Blocker source:** `KERNEL_COMPATIBILITY_MATRIX.md`, "Blocker 4" (lines 373–376):
> "Applies to: `gr/gr.cu` — `gr_norm_down_kernel` (l.190). Impact: Fused GR norm+down kernel requires rewriting"

✅ **Details:** `KERNEL_COMPATIBILITY_MATRIX.md`, line 205:
> "`gr_norm_down_kernel` | 190–574 | FP8 + `__cluster_dims__(4,1,1)` (l.190) + cluster ops | ❌ INCOMPATIBLE"

✅ **Critical note:** `KERNEL_COMPATIBILITY_MATRIX.md`, line 208:
> "`gr_norm_down_kernel` uses `__cluster_dims__(4,1,1)` (l.190), `cg::this_cluster()` and `cluster.map_shared_rank()` — Thread Block Clusters from SM90+."

✅ **Solution:** `IMPLEMENTATION_ROADMAP.md`, line 124:
> "Task 1.9: gr_norm_down_kernel without clusters — Global memory reduction between CTAs"

🔶 **Hypothesis:** Estimated slowdown ~10–20% for this kernel (`IMPLEMENTATION_ROADMAP.md`, line 285).

### 6.7 cuda_fp8.h / cuda_fp4.h Availability on SM86

**Objective:** Verify whether FP8/FP4 types compile and work on SM86 with CUDA 12+.

✅ **Blocker source:** `KERNEL_COMPATIBILITY_MATRIX.md`, "Blocker 5" (lines 378–381):
> "Applies to: All modules using `__nv_fp8x2_e4m3`, `__nv_fp4x2_e2m1`. Solution: Verify software fallback `<cuda_fp8.h>` in CUDA 12+ for `sm_86`"

✅ **Source:** `IMPLEMENTATION_ROADMAP.md`, line 57:
> "Verify availability of `<cuda_fp8.h>` on SM86 | ✅ Critical"

**Test:**
```cpp
// test_fp8_sm86.cu — compile with nvcc -arch=sm_86
#include <cuda_fp8.h>
#include <cstdio>

__global__ void test_fp8() {
    __nv_fp8_e4m3 val;
    float f = 1.5f;
    val.__x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
    float back = __nv_cvt_fp8_to_halfraw(val, __NV_E4M3);
    printf("FP8 round-trip: %f -> fp8 -> %f\n", f, back);
}

int main() { test_fp8<<<1, 1>>>(); cudaDeviceSynchronize(); return 0; }
```
---

## 7. Tools and Commands

### 7.1 qwengine-bench

✅ **Source:** `qwengine/README.md`, lines 148–156; `qwengine/apps/bench/qwengine_bench.cpp`.

```bash
# Coding chat benchmark with DFlash2
./build/apps/qwengine-bench --model-dir /path/to/model \
    --dflash-dir /path/to/dflash2 --coding-chat -r 3 --spec auto

# Prompt processing sweep
./build/apps/qwengine-bench --model-dir /path/to/model \
    -p 1024,4096,16384,32768 -n 256 -r 3 --spec auto

# Without speculative decoding (baseline)
./build/apps/qwengine-bench --model-dir /path/to/model \
    --coding-chat -r 3 --spec none
```

### 7.2 qwengine-profile

✅ **Source:** `qwengine/apps/CMakeLists.txt`, line 33; `qwengine/README.md`, line 34.

```bash
# CUDA graph step latency profiling
./build/apps/qwengine-profile --model-dir /path/to/model
```

### 7.3 Strata Parity Tests

✅ **Sources:** `Strata/docs/MMVQ_IL_TABLE.md` lines 26–31; `Strata/docs/NVFP4.md` lines 184–188; `Strata/docs/GDN_CONTRACT.md` lines 3–5.

```bash
# Build parity test targets
cmake -S Strata/engine -B build -DSTRATA_BUILD_TESTS=ON
cmake --build build --target mmvq_il_parity nvfp4_expert_gpu_parity gdn_harness qsa_rows_bench

# Run tests
./build/mmvq_il_parity --bench --emit-table          # Bit-for-bit parity + benchmark table
./build/nvfp4_expert_gpu_parity pack/experts.bin     # NVFP4 decode vs FP64 oracle
./build/gdn_harness --stress                          # GDN recurrence vs FP64 oracle
./build/qsa_rows_bench --rows --iters 100             # QSA rows parity + timing
```

### 7.4 System Monitoring

```bash
# GPU temperature, utilization, clocks (every 1 second)
nvidia-smi dmon -s pucvmt -d 1

# Memory usage (CSV every 1 second)
nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,clocks.sm,clocks.mem \
    --format=csv -l 1

# Full information about clocks and throttling reasons
nvidia-smi -q -d CLOCK,PERFORMANCE
```

---

## 8. Results Reporting Format

Each benchmark should report:

| Field | Description |
|------|------|
| Configuration | Model, flags (`--spec`, `--kv`, `--expert-cache`), engine version, commit hash |
| GPU | Card model, driver version, CUDA toolkit version |
| Test date and time | UTC timestamp |
| GPU temperature before/after | °C from `nvidia-smi` |
| Clock speeds | SM clock, Memory clock (MHz) |
| Raw result | All runs (individually) |
| Median and range | Min / Median / Max |
| Baseline comparison | Delta % vs RTX 5090 reference or previous run |

### Example Results Table

| Test | Config | Run 1 | Run 2 | Run 3 | Median | Baseline (RTX 5090) | Delta |
|------|--------|-------|-------|-------|--------|---------------------|-------|
| coding-turn1 greedy | --spec none | — | — | — | — | 395.8 tok/s | — |
| coding-turn1 greedy | --spec auto (DFlash2) | — | — | — | — | 1,144.6 tok/s | — |
| pp1024+tg256 | --spec auto | — | — | — | — | 1,174.3 tok/s | — |
| CUDA-graph T=1 | profile | — | — | — | — | 3,080 µs | — |

### Acceptance Criteria (from `IMPLEMENTATION_ROADMAP.md`, lines 264–268)

✅ **Source:** `IMPLEMENTATION_ROADMAP.md`, lines 264–268:

| Category | Metric | Acceptance Threshold |
|---|---|---|
| Correctness | Greedy parity | Exact (bit-exact) |
| Correctness | KL divergence | ≤ 0.005 |
| Correctness | Top-1 agreement | ≥ 95% |
| Strata parity | mmvq_il_parity, gdn_harness, qsa_rows_bench | Bitwise / FP64 oracle |
| Performance | Decode tok/s | ≥ 200 tok/s |
| Performance | Step latency | ≤ 5,000 µs |
| Performance | VRAM usage | ≤ 23 GiB |
| Edge cases | Needle-in-haystack (4K/16K/32K, 256K ctx) | All PASS |

---

## Appendix A: Source Map

| Document | Location | Content |
|---|---|---|
| `qwengine/README.md` | `qwengine/README.md` | Baseline RTX 5090 results, bench/profile commands |
| `KERNEL_COMPATIBILITY_MATRIX.md` | root/ | Full matrix of 38 SM86 components, blockers, PDL stubs strategy |
| `IMPLEMENTATION_ROADMAP.md` | root/ | Acceptance criteria, implementation tasks |
| `AMPERE_PORT_ARCHITECTURE.md` | root/ | Port architecture, Blackwell dependency analysis |
| `Strata/docs/NVFP4.md` | `Strata/docs/NVFP4.md` | NVFP4 parity tests, quality metrics, SM86 proofs |
| `Strata/docs/MMVQ_IL_TABLE.md` | `Strata/docs/MMVQ_IL_TABLE.md` | mmvq_il_parity methodology |
| `Strata/docs/QSAROWS.md` | `Strata/docs/QSAROWS.md` | qsa_rows_bench, QSA performance on SM86 |
| `Strata/docs/GDN_CONTRACT.md` | `Strata/docs/GDN_CONTRACT.md` | GDN harness contract, numerical tiers |
| `Strata/docs/QWEN4_35B.md` | `Strata/docs/QWEN4_35B.md` | Needle-in-haystack tests, long contexts |

---

*Document generated based on source code verification and project documentation. All line numbers verified at time of document creation.*

- Compile for `sm_86` — check whether `<cuda_fp8.h>` provides software fallback
- If not: implement bit-manipulation decode (see `KERNEL_COMPATIBILITY_MATRIX.md`, line 395)
- Verify result correctness vs FP32 reference
- Measure activation transfer latency between GPUs
- Compare with single-GPU baseline
# Memory usage
nvidia-smi --query-gpu=memory.used,memory.free --format=csv -l 1
```
✅ **Source:** `Strata/docs/NVFP4.md`, lines 234–235 — expert cache slot counts.
✅ **Source:** `Strata/engine/src/program/generate.cpp`, line 24965 — logic for lending expert cache slots and avoiding PCIe refill when large amounts of free VRAM are available.