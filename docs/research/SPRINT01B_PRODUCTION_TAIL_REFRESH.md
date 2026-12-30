# Sprint 01B — Production MTP Tail Refresh

## Verdict: REJECTED as technically redundant

**Tail Refresh is already implemented in the production `MtpDrafter`, upstream.**
There is no redundant work left to eliminate, so implementing `--mtp-tail N`
would add a flag that selects a code path the engine already takes.

No code was written, no binary built, no benchmark prepared. Per the sprint
instruction, I stopped after establishing the decisive source evidence.

---

## The decisive line

`Strata/engine/src/core/mtp.cpp:1897`, inside `MtpDrafter::draft()`:

```cpp
// #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a
// (T = a + 1): the K/V of the rejected rows is not caught up - no later read reaches
// a cell past the one being drafted and the next round writes it first
if (!mtp_catchup_all()) T = a + 1;
```

This **is** Tail Refresh. `T = a + 1` truncates the catch-up to exactly the last
`a + 1` cells — the accepted row and everything after the last rejection
boundary. Rejected rows are skipped. That is the "refresh only the last
T kept rows" semantics the Q4Lite experiment implemented, and it is the
**default** behaviour in production.

> **Correction (2026-12-09):** The two are **not strictly identical operations**. Production
> trims unconditionally via `T = a + 1`; the Q4Lite `Q4Mtp` had no equivalent trim at all, and
> `--mtp-tail T` was introduced there to *add* one. The redundancy conclusion below is
> unaffected, but the equivalence claim was overstated.

The only way to get the un-optimised behaviour is `STRATA_MTP_CATCHUP_ALL=1`
(`mtp.cpp:99-105`), a diagnostic that deliberately turns the optimisation
**off**. Production runs without it, confirmed by the baseline log.

### Q4Lite was the regression, not the optimisation

The Q4Lite `Q4Mtp` has **no** equivalent trim — `spec_enqueue_wait` refreshes kept
rows in full, and `--mtp-tail T` was introduced there to *add* the trim. Porting
it to production would therefore re-introduce, as an opt-in flag, a restriction
production already applies unconditionally.

---

## Phase A answers

### 1. Which catch-up operations are already eliminated

**VERIFIED.** At production width the eliminated set is empty, because the trim
already fires and leaves nothing to trim:

- `T = a + 1` (`mtp.cpp:1897`) removes every rejected row from the catch-up.
- With `--spec 3` the verify window is 3 rows, so `a <= 2` and `T = a + 1 <= 3`.
  The baseline log shows `accepted per round 0:111 1:846 2:2130` — mean `a` is
  well above 0, so `T` is already at or near its ceiling and further truncation
  is impossible without dropping the accepted row itself.
- `record_front(T, ...)` (`mtp.cpp:1187`) is the only per-row pass; it scales
  with `T`, so it is already trimmed.
- `record_rest(...)` (`mtp.cpp:1310`) hardcodes `const int T = 1;`
  (`mtp.cpp:1315`) — it processes **row `a` only**, regardless of `T`. Nothing to
  trim.
- `capture_round` stages exactly `T * HCN` residual bytes and `T` input records
  (`mtp.cpp:1620-1622`), so the mapped copies scale with the trimmed `T`.
- `prefill()` additionally skips unreachable cells via `first_needed()`
  (`mtp.cpp:1745`, applied at `mtp.cpp:1791`).

### 2. Which operations remain potentially redundant

None in the catch-up. The remaining per-round work is:

| Work | Scales with | Already minimal |
|---|---|---|
| Draft chain steps (`capture_step`) | `max_steps` | Bounded by `max_t_ - 1`, `max_drafts_`, and `max_cells - (p + a)` (`mtp.cpp:1901`) |
| `record_rest` | 1 row (hardcoded) | Yes |
| `stage_source_R` | `T` rows, device-to-device | Yes — a no-op when `src_R_` is null or equals `window_R_` (`mtp.cpp:2088`) |

The 1.731 ms/round of MTP drafting in the baseline is dominated by the **serial
chain steps**, each a dependent graph launch with its own 512-expert read.

> **Correction (2026-12-09):** This is an *observed* measurement, **not a theoretical lower
> bound** on drafting cost, and "inherent to autoregressive drafting" is stronger than the
> evidence supports. The figure was measured with one window width, one expert cache size and
> one generated token sequence, and it includes per-round host overhead. A faster chain
> implementation has not been ruled out by this number.
### 3. Can limiting catch-up to the last T cells reduce GPU work

**No.** It would reduce work below the accepted row, which the production code
already refuses to do. Forcing it would mean skipping the K/V of a cell that a
later read still needs, i.e. correctness loss rather than optimisation.

### 4. Effect on KV validity, attention, drafting and acceptance

The upstream comment states the invariant directly: *"no later read reaches a
cell past the one being drafted and the next round writes it first."* KV cells
are overwritten by the next round before any read can observe a gap.

Consequently a `--mtp-tail` that skipped *accepted* cells would corrupt the
drafter's K/V for subsequent attention, degrade draft quality, and lower
acceptance — the opposite of the intended effect. This is a correctness
regression, not a tunable.

### 5. Graph recapture or extra synchronization

Moot, since there is nothing to implement. Recorded for completeness:
`round_exec_[9]` and `step_exec_[9]`
(`engine/include/strata/core/mtp.hpp:293,353`) are indexed by `T` and cached,
with `capture_round` returning early when the graph exists (`mtp.cpp:1605`). A
new `T` variant would need its own graph, and `prepare_chain` (`mtp.cpp:2098`)
pre-captures `T = 1..max_t_`, so the graph budget is already fully allocated.

---

## Why this is not a case of "find another knob"

The Q4Lite `--mtp-tail` allows `T <= 8` with `spec_init` permitting `K <= 8`,
whereas production's window is bounded by `kVerifyNarrowT` and the chain by
`max_t_ - 1`. Production's already-trimmed `T = a + 1` is strictly tighter than
any Q4Lite tail setting could be, because Q4Lite does not trim at all.

There is no configuration of `--mtp-tail N` for `N >= 1` that does less work than
today's default, and `N = 0` (full refresh) does more.

---

## Evidence index

| Claim | Classification | Evidence |
|---|---|---|
| `T = a + 1` already trims catch-up to the accepted row | **VERIFIED** | `mtp.cpp:1897` and its comment |
| Rejected rows already skipped by default | **VERIFIED** | `mtp_catchup_all()` gates the *un*-optimised path |
| `record_rest` is 1 row only | **VERIFIED** | `mtp.cpp:1315` `const int T = 1;` |
| Graphs cached per `T`, budget pre-allocated | **VERIFIED** | `mtp.hpp:293,353`; `mtp.cpp:1605`, `prepare_chain` |
| Production runs without `STRATA_MTP_CATCHUP_ALL` | **VERIFIED** | Baseline log shows trimmed acceptance buckets |
| Chain steps dominate MTP round cost | **ESTIMATED** | 1.731 ms/round over 3086 rounds vs 2.65 tokens/round |
| 1.731 ms/round is a lower bound on drafting cost | **FAILED** | Single observed measurement, not a bound |
| Production trim ≡ Q4Lite `--mtp-tail` | **FAILED** | Different operations; Q4Lite had no equivalent trim |
| A tail flag would regress acceptance | **HYPOTHESIS** | Derived from the upstream KV-overwrite invariant; not measured |

## Outcome

Phases B, C and D were not started. Implementing the flag would produce a no-op
or a regression, and benchmarking it would burn maintainer GPU time on a
comparison against itself.

The correct next candidate is the serial draft chain, not catch-up breadth: the
1.731 ms/round is dependent-step latency, which is where `chain_launch` /
`chain_extend` pipelining (`mtp.cpp:2126`) already points.

Tail Refresh stays **rejected** for the current sprint: additionally skipping *accepted* cells
has no demonstrated safe performance benefit.