# Experimental Strata Patches

Version-controlled patches for experimental Strata engine changes that are not
part of the pinned upstream baseline.

## Why patches live here

`Strata/` is a **pinned, separately managed upstream checkout** that is excluded
from the Inferion repository by `.gitignore` (see
`docs/research/UPSTREAM_SOURCES.md`). It cannot carry Inferion commits, and the
Inferion repository cannot contain upstream blobs. Patches are therefore the
correct exchange format: they are reviewable, apply cleanly against a known pin,
and preserve upstream authorship and licensing.

## Pinned baseline

| Field | Value |
|-------|-------|
| Repository | https://github.com/Niko1221/Strata |
| License | MIT |
| Pinned commit | `a653051aedbb93dd99473d8bbc6ad23461bb65f6` |
| Branch | `pr8149` |

`cmake/StrataPinned.cmake` enforces this pin. `inferion_require_strata()` fails
the configure step unless the checkout's `HEAD` is exactly the commit above.

## Patch list

| File | Applies to | Upstream origin | Status |
|------|------------|-----------------|--------|
| `0001-mtp-tail-refresh-q4lite.patch` | `a653051ae` | Adapted from `de8d8c508` (Niko1221, MIT) | Local only — **NOT** on the production path |

## Applying a patch

From a clean Strata checkout at the pinned commit:

```bash
git clone https://github.com/Niko1221/Strata.git
cd Strata
git checkout a653051aedbb93dd99473d8bbc6ad23461bb65f6
git am <path/to/inferion>/docs/research/patches/0001-mtp-tail-refresh-q4lite.patch
```

Use `git am` (not `git apply`) when reproducing a patch that already carries
authorship, so the original author and date are preserved.

## Rollback

Rollback is **always** `git checkout a653051ae -- <file>` against the pin, or a
fresh clone. Never rely on `.bak` files. For the tail-refresh patch specifically,
all four `.bak` files that existed during development were verified
byte-identical to `a653051ae` (see the verification note below), so they added no
recoverable state beyond what Git already holds.

## Reproducing the tail-refresh build

```powershell
# Inferion configures the pinned checkout and builds it as an ExternalProject.
# INFERION_STRATA_ALLOW_DIRTY=ON is required only because the checkout is at
# 451002997 rather than the pin; it does not weaken the pin check.
cmake -S . -B build-recovery/mtp-tail-refresh `
  -DINFERION_ENABLE_STRATA_Q4LITE=ON `
  -DINFERION_STRATA_ALLOW_DIRTY=ON
cmake --build build-recovery/mtp-tail-refresh --target inferion_strata_q4lite
```

Note that this builds `strata-q4-lite`, **not** the production `strata.exe`.
See `docs/research/SPRINT01_PRODUCTION_PATH.md` for why that matters.

## Verification record

The patch was validated end-to-end in a throwaway worktree at the pin, then
removed. Recorded so the result does not have to be re-derived.

**Reproduces the commit exactly.** `git am` of this patch onto `a653051ae`
produces a tree with an empty diff against `451002997`:

```
$ git checkout a653051ae            # the pin
$ git apply --check <patch>         # exit 0
$ git am <patch>                    # exit 0
$ git diff --stat 451002997 HEAD    # empty
```

Authorship and date survive the round trip:

| Field | Value |
|-------|-------|
| Subject | `perf(mtp): add tail refresh and confidence gating for speculative decoding` |
| Author | `michupeel <y54jmtpsw6@privaterelay.appleid.com>` |
| Date | `Wed Dec 9 21:25:00 2026 +0100` |

**Encoding caveat.** Generate this file with byte-exact redirection, not
PowerShell `>` or `Out-File`:

```
git format-patch -1 <sha> --stdout > patch.patch      # cmd.exe / git bash
```

PowerShell's `>` writes UTF-16LE and `Out-File -Encoding utf8` prepends a BOM.
Both make `git am` fail with `Patch format detection failed`, while
`git apply --check` still passes — so the breakage is easy to miss. The stored
file must start with the bytes `From ` (0x46 0x72 0x6F 0x6D 0x20).

Recorded for auditability. Each `.bak` blob hash was compared against the blob
hash of the same path at `a653051ae`:

| File | `.bak` blob | `a653051ae` blob | Identical |
|------|-------------|------------------|-----------|
| `q4_mtp.cu` | `aff69e6e41ba0fa1196240056ac321dcff995147` | `aff69e6e41ba0fa1196240056ac321dcff995147` | yes |
| `q4_mtp.hpp` | `87997c46c73c678eb799cc4749b1b81b020c46dd` | `87997c46c73c678eb799cc4749b1b81b020c46dd` | yes |
| `q4_spec.cu` | `92095806032d18f8dcc3dbc186788b8c05c0c635` | `92095806032d18f8dcc3dbc186788b8c05c0c635` | yes |
| `q4_spec.hpp` | `96e4c332f3b216a14a4cab934437a8f56b6ac29f` | `96e4c332f3b216a14a4cab934437a8f56b6ac29f` | yes |

## Licensing and provenance

The tail-refresh patch is adapted from upstream Strata commit `de8d8c508`
("q4lite + spec: C1 structured-output drafting, opt-in"), authored by Niko1221
and distributed under the upstream **MIT** license. Per `AGENTS.md` §7, the
upstream MIT notice governs this adaptation and must not be replaced with
Apache-2.0. The patch header retains the original upstream reference.

Per-component provenance is tracked in `THIRD_PARTY_NOTICES.md`.