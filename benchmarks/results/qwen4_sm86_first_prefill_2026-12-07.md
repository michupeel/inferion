# Qwen4 SM86 first native inference attempt

Date: 2026-12-07

## Configuration

- GPU: NVIDIA RTX 3090, SM86, 24 GiB
- Model: Qwen4-35B-A3B UD-Q4_K_S
- Engine: pinned Strata 0.1.75.0
- Upstream revision: a653051aedbb93dd99473d8bbc6ad23461bb65f6
- Context: 2048
- Spec: 2
- Prefill chunk: 256
- Sampling: greedy
- MTP: excluded from prepared trunk

## Verified results

- Model preparation: PASS
- Native GGUF loading: PASS
- PLE IQ4_NL loading: PASS
- CUDA SM86 initialization: PASS
- Native projections: 496
- Native projection weights: 1770.66 MiB
- PCIe host-to-device bandwidth: 26.8 GB/s
- Pinned expert arena: 18.00 GiB
- Prefill: 29 tokens in 370.5 ms
- Prefill throughput: 78.3 tokens/s

## Blocking issue

Decode did not start.

Engine exit code: 2

The speculative verification path requires the device
residency table, expert profile, expert cache and token graph.

## Next experiment

Enable expert residency using the prepared uniform profile.
Use direct PLE I/O to reduce host memory pressure.

No generated tokens or decode throughput have been verified.
These results describe the integrated upstream engine,
not independently optimized Inferion kernels.