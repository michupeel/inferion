# Upstream-First Integration Decision

## Scope and evidence

**VERIFIED.** The local references are pinned at qwengine
`93bb63a8dc88311b7d2fa682ee0d9b8169db8065` and Strata
`a653051aedbb93dd99473d8bbc6ad23461bb65f6`. This decision is based on source
inspection only. No GPU execution was performed.

**VERIFIED.** qwengine is a complete Qwen4-35B-A3B engine, including
safetensors loading, model state and CUDA step graphs in `src/model/`, serving
and tokenizer/sampling in `src/serve/` and `src/text/`, and GDN, QSA, MoE,
MTP, DFlash2 and head kernel families in `src/kernels/`. Its top-level
`CMakeLists.txt`, however, refuses every CUDA architecture except `120a`.
The source also contains Blackwell-specific design assumptions such as native
E2M1 conversion in `src/kernels/linear/quantize.cu`. It is therefore not an
SM86 inference-core baseline without a broad kernel-porting effort.

**VERIFIED.** Strata contains a standalone Qwen4-35B-A3B engine at
`engine/src/q4lite`. Its `CMakeLists.txt` declares `Q4LITE_CUDA_ARCH` with a
default of `86`, creates `q4lite_core` for model-container/manifest, quant
codec, PLE and storage code, `q4lite_gpu` for the model, GDN, QSA, MoE, MTP,
speculation, elastic expert and KV implementation, and the `strata-q4-lite`
executable. `include/strata/q4lite/q4_manifest.hpp` validates the
`qwen4_moe` model type and records the model geometry. This is the only
inspected complete local subsystem that is explicitly configured for the
target architecture and model.

**VERIFIED.** Strata's general CUDA build accepts SM86. Its CUDA toolchain
documents 75, 86, 89 and 120 as supported architectures in
`engine/cmake/backends/cuda.cmake`. Its fused expert implementation in
`engine/src/prefill/moe_fused_iq.cu` has explicit IQ4_XS and Q6_K handling,
including SM86-class capability selection. The Blackwell-only FP4 targets are
isolated in `strata_pf_fp4`, which selects only SM120/121 code objects.

**VERIFIED.** `engine/src/split` is a complete but distinct Qwen3.8-Flash-Next
multi-card executable. It is not a Qwen4 component despite its SM86 support,
so it cannot be used as the first Qwen4 inference path.

## Architecture selection

Select **C, a hybrid modular architecture**, starting with Strata q4lite as
the complete inference baseline. The first integration milestone retains the
q4lite model execution, artifact loading, sampling, state, GDN, QSA, MoE,
MTP, CUDA graphs and scheduling as one coherent subsystem. Its standalone
driver accepts token IDs from the model tokenizer. The Strata host owns
text tokenization and chat templates. Inferion
adds an integration boundary and later introduces narrowly scoped SM86
optimization candidates behind parity tests.

This has the shortest credible path to real Qwen4-35B-A3B generation on an
RTX 3090. It avoids the SM120-only qwengine backend and avoids coupling the
unrelated Strata split engine to Qwen4.

qwengine remains the model-specific comparison source. Its Qwen4 dimensions,
safetensors mapping, serving semantics, prompt lookup and DFlash2/MTP design
are valuable input for tests and later adaptations, once each dependency is
portable to SM86.

| Candidate | Finding | Decision |
| --- | --- | --- |
| A, qwengine core with Strata backend | qwengine’s model and engine layers depend on its SM120-only kernel contract and safetensors format | Deferred |
| B, Strata core with qwengine components | q4lite already owns the Qwen4 model path, so replacing parts before first-token parity adds integration risk | Deferred |
| C, q4lite baseline with isolated additions | Complete SM86-targetable Qwen4 path, with qwengine retained as a validated source of later modules | Selected |

## Reuse boundaries

| Subsystem | Verified source and integration boundary |
| --- | --- |
| Model loading and tensors | `q4_file.cpp` and `q4_model.cu` bind the Qwen4 manifest and tensors. Reuse the Strata container, GGUF reader and CPU quant codecs with them. qwengine's safetensors path uses a different storage contract. |
| Quantized GEMV and GEMM | q4lite keeps `q4_gemv.cu`, `q4_moe.cu` and shared Ling S_K and Q8 kernels. The independent native MMVQ baseline exposes IQ4_XS and Q6_K for one to eight tokens. It does not replace q4lite's expert kernels. |
| GDN and attention | q4lite retains `q4_gdn.cu`, `q4_attn.cu` and the shared mixer source list, including QSA indexing and selection. |
| MoE, memory and scheduling | The router, `q4_moe.cu`, `q4_tier.cu` and `q4_elastic.cu` manage expert residency, pinned host memory and transfer. |
| KV and recurrent state | `q4_engine.cu`, `q4_kv_elastic.cu` and the token mixers own per-slot state and verification. Load the matching PLE table with the model. |
| MTP, speculative decoding and CUDA graphs | The q4lite MTP and speculation modules share engine state and graphs. Validate the plain greedy path before enabling the MTP sidecar. |
| Multi-GPU | q4lite opens one GPU. Its host memory expert tier does not shard work across GPUs. |

## Build and first-token validation

1. Build `strata-q4-lite` from the pinned `engine/src/q4lite` with
   `-DQ4LITE_CUDA_ARCH=86`.
2. Provide a legally obtained Qwen4-35B-A3B `.strata v1.1` pack whose manifest
   identifies `qwen4_moe`, plus the corresponding tokenizer/template and any
   MTP sidecar selected by the pack.
3. Run q4lite's CPU-only artifact, manifest and codec checks before CUDA
   validation. Run the maintained GPU smoke/parity path only when the owner
   has stopped the development workload.
4. Record output-token parity before applying Inferion candidates. The first
   performance comparison must separate prompt processing from fresh decode.

Set `INFERION_STRATA_SOURCE_DIR` only when the pinned checkout is outside
`Strata`. Use a fresh `INFERION_BUILD_DIR` when switching toolchains. Both
targets require a C++20 host compiler accepted by NVCC. MSVC 19.29 fails
to compile q4lite's serving code and MMVQ's CUDA template lambdas. The local
CUDA 13.0 and MSVC 19.50 pairing requires the explicit NVCC version-guard
override `-DCMAKE_CUDA_FLAGS=--allow-unsupported-compiler`. Set
`INFERION_MSVC_PATH` to the selected MSVC tools directory when using
`scripts/build.bat`.

```powershell
.\scripts\build.bat -DINFERION_ENABLE_STRATA_Q4LITE=ON -DINFERION_STRATA_MMVQ=ON
$build = if ($env:INFERION_BUILD_DIR) { $env:INFERION_BUILD_DIR } else { 'build-recovery' }
ctest --test-dir $build --output-on-failure
```

After releasing the GPUs, run the compiled MMVQ validator and then the
standalone engine. Set `$build` to the build directory and provide a
matching Qwen4 Compact `.strata` pack, PLE GGUF and comma-separated prompt
IDs from the model tokenizer. Keep the CUDA runtime DLL on `PATH`.

```powershell
& "$build/validate_strata_mmvq.exe" --device 0
& "$build/strata-q4lite/strata-q4-lite.exe" --model $model --ple-gguf $ple `
    --ids-file $ids --gen 8 --gpu 0 --chunk 256 --max-context 2048 --usage-profile off
```

For fresh-token timing, substitute `--prompts $ids --gen 256` for
`--ids-file $ids --gen 8`. The upstream driver reports prefill and fresh
decode separately. Record the model, PLE, input IDs, context, driver,
hardware and toolchain alongside the results.

## Licensing and provenance gate

**VERIFIED.** qwengine is Apache-2.0 and its `NOTICE` lists inherited Apache
projects and vendored MIT/Public-Domain dependencies. Strata is MIT licensed.
Strata's vendored GGML and gguf-py documentation identifies llama.cpp commit
`3cf03257f219afbe7334045ff7c6a06ac68c627d` and MIT licensing.

Before copying any source, retain its copyright header and license text,
record the exact upstream path, commit, author attribution and local
modification in `THIRD_PARTY_NOTICES.md` and `docs/provenance.json`. An import
must preserve the upstream implementation as a baseline and keep Inferion
candidates separately named and tested.

## Constraints

The inspected source establishes a compile target, not a measured RTX 3090
throughput result. GPU benchmarking remains a maintainer-run operation while
the development inference service owns the GPUs.

## Reference kernel lab correctness

**VERIFIED.** The archived standard run at `4b2e313` reported 15/60 passes.
Replaying the deterministic fixtures with only exact FP16 output rounding
reproduced all 60 gate decisions and matched the recorded relative L2 to
within `1.0e-9`. In the replay, 24 cases exceeded both absolute thresholds,
21 exceeded only the mean threshold, and 15 passed. The archive contains
aggregate metrics, so per-output equality with the GPU run remains untested.

The lab now reports metrics against the FP64 reference and its directly
FP16-rounded counterpart. Acceptance uses the FP32 dot-product forward-error
bound for each reduction path, with the endpoints rounded to FP16. The
reference workloads are one-token projections. The standard profile covers
nine distinct projection shapes and labels them as decode GEMV.
