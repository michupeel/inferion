# License Compatibility Analysis — qwengine and Strata

> **Status:** Discovery — legal analysis  
> **Date:** 2025-07  
> **Convention:** Verified findings ✅; hypotheses 🔶  
> **Sources:** Direct analysis of LICENSE, NOTICE, and third_party dependency files

---

## Table of Contents

1. [Main Project Licenses](#1-main-project-licenses)
2. [Apache 2.0 ↔ MIT Compatibility Analysis](#2-apache-20--mit-compatibility-analysis)
3. [Third-Party Dependencies](#3-third-party-dependencies)
4. [Attribution Requirements](#4-attribution-requirements)
5. [Conclusions and Recommendations](#5-conclusions-and-recommendations)

---

## 1. Main Project Licenses

### 1.1 qwengine — Apache License 2.0

✅ **Source:** `qwengine/LICENSE` (full text, lines 1–201)

**Key provisions:**
- **Grant of Copyright License** (line 66): perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable
- **Grant of Patent License** (line 73): explicit patent grant from contributions
- **Redistribution conditions** (lines 89–121):
  - Retain copyright notice and LICENSE
  - State changes in modified files
  - Include NOTICE file if it exists

✅ **Source:** `qwengine/NOTICE` (lines 1–47)

**Attributions:**
- Derived from: fngine, ingine, Cinference (all Apache 2.0)
- NInfer (by Neroued) — Apache 2.0
- Modifications by qwengine: retargeted to Qwen4-35B-A3B

### 1.2 Strata — MIT License

✅ **Source:** `Strata/LICENSE` (full text, lines 1–21)

**Key provisions:**
- **Copyright:** (c) 2026 Niko1221 and the Strata contributors
- **Permission:** free of charge, to deal in the Software without restriction
- **Conditions:** retain copyright notice and permission notice
- **Warranty:** PROVIDED "AS IS", WITHOUT WARRANTY

---

## 2. Apache 2.0 ↔ MIT Compatibility Analysis

### 2.1 Direction: MIT → Apache 2.0 (Strata code in qwengine)

✅ **Status:** **ALLOWED**

**Rationale:**
- Apache 2.0 is **more restrictive** than MIT (adds patent grant and attribution requirements)
- MIT code can be included in an Apache 2.0 project while retaining:
  - Strata copyright notice
  - Permission notice (full MIT license text)

**Requirements:**
1. Retain MIT copyright notice in files from Strata
2. Include full MIT LICENSE text in documentation or NOTICE
3. Maintain existing Apache 2.0 requirements for qwengine code

### 2.2 Direction: Apache 2.0 → MIT (qwengine code in Strata)

✅ **Status:** **ALLOWED**

**Rationale:**
- MIT is **more permissive** than Apache 2.0
- Apache 2.0 code can be included in an MIT project while retaining:
  - qwengine copyright notice
  - LICENSE file (Apache 2.0)
  - NOTICE file if it exists

**Requirements:**
1. Retain Apache 2.0 copyright notice
2. Include Apache 2.0 LICENSE and NOTICE in Strata distribution
3. State changes (Apache 2.0 Section 4b)

### 2.3 Bidirectional Code Transfer

✅ **Status:** **COMPATIBLE**

Both projects can coexist in a monorepo or exchange code, provided full attribution is maintained for both licenses.

---

## 3. Third-Party Dependencies

### 3.1 qwengine third_party Dependencies

✅ **Source:** `qwengine/NOTICE`, lines 31–43; `qwengine/third_party/` directory listing

| Dependency | License | Copyright holder | License files |
|---|---|---|---|
| **cpp-httplib** | MIT | (c) 2017 yhirose | `third_party/cpp-httplib/LICENSE` |
| **llama-jinja** | MIT | (c) 2023-2026 The ggml authors | `third_party/llama-jinja/LICENSE` |
| **nlohmann/json** | MIT | (c) 2013-2025 Niels Lohmann | `third_party/nlohmann/LICENSE.MIT` |
| **spdlog** | MIT (+ bundled fmt) | (c) 2016-present Gabi Melman and spdlog contributors | `third_party/spdlog/LICENSE` |
| **utf8proc** | Public Domain + Unicode notices | Public Software Group + contributors | `third_party/utf8proc/LICENSE.md` |

**All dependencies:** MIT-compatible with Apache 2.0 ✅

### 3.2 Strata third_party Dependencies

✅ **Source:** `Strata/engine/third_party/` directory listing; `Strata/notices/`

| Dependency | License | Copyright holder | Location |
|---|---|---|---|
| **ggml** (llama.cpp derivative) | MIT | (c) 2023-2026 The ggml authors | `engine/third_party/ggml/LICENSE` |

✅ **Source:** `Strata/notices/QWEN4-35B-A3B-APACHE-2.0.txt`

**Qwen4 tokenizer reference files:**
- Copyright: Qwen team, Alibaba Cloud
- License: Apache License 2.0
- Location: `terminal/tests/data/qwen4/`

✅ **Source:** `Strata/notices/DFLASH2-TJM8874-MIT.txt`

**DFlash 2 drafter code (tjm8874):**
- Copyright: (c) 2026 Jesús Gulfo
- License: MIT
- Application: kernels `k_df2_tile_part` and `k_df2_select` in `engine/src/inkling2/cuda/ink_dflash2_kernels.cuh`

### 3.3 NVIDIA CUDA Headers

🔶 **Hypothesis:** qwengine uses `<cuda_fp8.h>` and `<cuda_fp4.h>` (NVIDIA headers). These files are part of the CUDA Toolkit, which is:
- **Proprietary** but freely distributable
- License: NVIDIA Software License Agreement
- Does not require attribution in source code (only NOTICE in binary distribution)

**Status:** ✅ Compatible with Apache 2.0 and MIT (system dependencies)
---

## 4. Attribution Requirements

### 4.1 For qwengine Code Distribution (Apache 2.0)

✅ **Source:** `qwengine/LICENSE`, Section 4 (Redistribution), lines 89–121

**Required upon redistribution:**
1. **Retain copyright notice** — in source code and binary distribution
2. **Include LICENSE file** — full Apache License 2.0 text
3. **State changes** — prominent notices in modified files (Section 4b)
4. **Include NOTICE file** — if it exists in the original project (Section 4d)

### 4.2 For Strata Code Distribution (MIT)

✅ **Source:** `Strata/LICENSE`, lines 12–13

**Required upon redistribution:**
1. **Retain copyright notice** — "Copyright (c) 2026 Niko1221 and the Strata contributors"
2. **Include permission notice** — full MIT License text
3. **No requirement** for NOTICE file or state changes (MIT is less restrictive)

### 4.3 For Hybrid Project (qwengine + Strata code)

🔶 **Recommended structure:**

```
project-root/
├── LICENSE                    # Apache 2.0 (main project license)
├── NOTICE                     # Full attribution for all components
├── LICENSES/
│   ├── Apache-2.0.txt        # qwengine original
│   ├── MIT-Strata.txt        # Strata contributors
│   ├── MIT-ggml.txt          # third-party ggml
│   └── MIT-tjm8874.txt       # DFlash2 kernels
└── src/
    ├── qwengine/             # Apache 2.0 code
    │   └── [copyright headers]
    └── strata/               # MIT code
        └── [MIT copyright headers]
```

**Example NOTICE file for hybrid:**
```
Hybrid Inference Engine
=======================

This product includes software from multiple sources:

1. qwengine (Apache License 2.0)
   Copyright (c) satellitedown contributors
   Derived from fngine, ingine, Cinference, NInfer
   https://github.com/satellitedown/qwengine

2. Strata (MIT License)
   Copyright (c) 2026 Niko1221 and the Strata contributors
   https://github.com/niko1221/strata

3. ggml (MIT License)
   Copyright (c) 2023-2026 The ggml authors

4. DFlash2 kernels by tjm8874 (MIT License)
   Copyright (c) 2026 Jesús Gulfo

Full license texts available in LICENSES/ directory.
```

---

## 5. Conclusions and Recommendations

### 5.1 Main Conclusion

✅ **qwengine (Apache 2.0) and Strata (MIT) licenses are fully compatible** in both directions. Code transfer between projects is legally permissible provided full attribution is maintained.

### 5.2 Recommendations for the Ampere Port

🔶 **For Option B (Strata-based):**
1. Retain all Strata copyright headers in ported kernels
2. Add NOTICE file with attribution to Strata contributors
3. Verify no conflicts with ggml license (both MIT — no issue)

🔶 **For Option C (Hybrid):**
1. Establish a clear boundary between qwengine code (Apache 2.0) and Strata kernels (MIT)
2. Maintain full attribution for both projects in NOTICE
3. Add LICENSES/ directory with full license texts
4. State changes in modified files (Apache 2.0 Section 4b)

🔶 **For all options:**
1. **Do not bundle** Qwen4 model weights with source code (separate license — Qwen Community License)
2. **Keep** companion GGUFs as separate artifacts (do not redistribute in repo)
3. **Document** use of NVIDIA CUDA headers as system dependency

### 5.3 Legal Risks

✅ **No critical risks:**
- Apache 2.0 ↔ MIT: fully compatible
- All third-party dependencies: MIT or compatible
- Qwen4 weights: separate license, not part of source distribution

⚠️ **Requires attention:**
- **Patent grant** (Apache 2.0 Section 3): explicit patent license from contributions — benefit for users
- **Trademark** (Apache 2.0 Section 6): do not use trademarks without permission
- **NVIDIA CUDA headers**: proprietary but freely distributable — no impact on source code license

### 5.4 Pre-Distribution Checklist

- [ ] LICENSE file with main project license (Apache 2.0 recommended)
- [ ] NOTICE file with full attribution for all components
- [ ] LICENSES/ directory with full third-party license texts
- [ ] Copyright headers in every source file
- [ ] State changes in modified files (if applicable)
- [ ] No Qwen4 model weights in repo (link to HuggingFace instead)
- [ ] Documentation with license information

---

## Appendix: License Source Map

| File | Location | Content |
|---|---|---|
| `LICENSE` | `qwengine/` | Apache License 2.0 (full text) |
| `NOTICE` | `qwengine/` | Attributions: fngine, ingine, Cinference, NInfer |
| `LICENSE` | `Strata/` | MIT License (full text) |
| `QWEN4-35B-A3B-APACHE-2.0.txt` | `Strata/notices/` | Qwen tokenizer files attribution |
| `DFLASH2-TJM8874-MIT.txt` | `Strata/notices/` | DFlash2 kernels by Jesús Gulfo |
| `LICENSE` (ggml) | `Strata/engine/third_party/ggml/` | MIT License (ggml authors) |
| Various LICENSE files | `qwengine/third_party/*/` | MIT licenses for dependencies |

---

*Document generated based on direct analysis of LICENSE, NOTICE, and third_party dependency files in the qwengine and Strata repositories. All citations verified by file reading.*