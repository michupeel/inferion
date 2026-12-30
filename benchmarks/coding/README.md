# Functional Coding Benchmark Suite — Phase 5

**Purpose:** bounded coding tasks with deterministic CPU-only tests that measure whether the
model can produce *complete, working* applications — not merely coherent tokens. The previous
8192-token workload established long-generation coherence but never executed a generated
program. This suite closes that gap for future phases.

**Status:** task definitions and evaluation infrastructure are prepared (CPU-only). No
inference has been run to populate results. GPU generation is a maintainer operation.

## Design constraints

- **Bounded:** every task is small enough for a complete answer within realistic token budgets
  (target: under ~2000 generated tokens including code and a short explanation).
- **Deterministic tests:** each task ships pytest-compatible tests that run on CPU in the
  development environment against extracted code, with no network, no GPU, no file side effects
  outside a temporary directory.
- **Isolated evaluation:** generated programs are never executed directly in the development
  environment. `scripts/coding-benchmark/evaluate_generated.py` runs each candidate in a
  subprocess with a wall-clock timeout, restricted working directory and captured output; the
  pytest suite itself runs separately against extracted source files.
- **Reproducible extraction:** the engine log's `output : TOKEN_ID ...` line is decoded to text
  with the model tokenizer; code blocks are extracted by language fence or whole-file heuristic;
  the first fenced block matching the task's expected filename wins.

## Task inventory (12 tasks)

| ID | Category | Prompt summary | Tests verify |
|----|----------|----------------|--------------|
| CB-01 | Algorithm implementation | Implement `top_k_frequencies(words, k)` returning the k most frequent words with counts, ties broken lexicographically | Counts, ordering, tie-break, empty input, k > distinct |
| CB-02 | Async programming | Implement `async def gather_with_limit(coros, limit)` using asyncio.Semaphore, preserving result order | Order preservation, concurrency cap observed, exception propagation |
| CB-03 | Data transformation | Implement `pivot_records(records, index, columns, values)` producing a dict-of-dicts with missing cells as None | Shape, missing handling, multi-column, empty records |
| CB-04 | SQL handling | Implement `upsert_batch(conn, table, rows)` with explicit transaction and optimistic concurrency on a version column | Commit semantics, conflict detection, rollback on error, WAL mode |
| CB-05 | Bug fixing | Given a broken binary-search-with-lower-bound function, return the corrected version | Boundary cases (empty, all-less, all-equal, insertion at end) |
| CB-06 | Refactoring | Extract a repeated retry-with-backoff pattern from three functions into one `retry_call(fn, attempts, base_delay)` | Behavior parity on success, exhaustion raises, delay sequence |
| CB-07 | State machine correctness | Implement `OrderStateMachine.transition(state, event)` for a pending/paid/shipped/cancelled/refunded order with illegal-transition errors | Full transition table, illegal events raise, terminal states |
| CB-08 | Retry logic | Implement `with_retries(fn, retries, delay_fn)` distinguishing retryable vs fatal exceptions | Retry count, fatal passthrough, delay function invocation order |
| CB-09 | Dependency resolution | Implement `resolve_order(deps)` topological sort with cycle detection raising `CycleError` | Linear chain, diamond, independent nodes, 2-node and self cycles |
| CB-10 | Concurrency-safe logic | Implement a bounded `ThreadSafeLRUCache(maxsize)` with get/put under concurrent workers | No lost updates under contention, eviction order, size bound |
| CB-11 | Algorithm implementation | Implement `merge_intervals(intervals)` merging overlapping/touching intervals | Disjoint, overlapping, touching, nested, empty, single |
| CB-12 | Data transformation | Implement `flatten_json(obj)` producing dotted-path leaves including list indices | Nested dicts, lists of dicts, empty containers, scalar root |

Each task directory under `benchmarks/coding/tasks/CB-XX/` contains:
- `prompt.txt` — the exact user prompt (English, bounded).
- `tests/test_solution.py` — deterministic CPU-only pytest suite importing the candidate module.
- `meta.json` — category, expected filename, token budget estimate, difficulty.
## Metrics collected per run

| Metric | Source |
|--------|--------|
| Functional test pass rate | pytest exit and per-test results against extracted code |
| Generation throughput (tok/s) | engine log `decode ... tok/s` via `scripts/parse_engine_log.py` |
| Generated token count | engine log / parser `generated_tokens` |
| Time to complete solution | wall time from launch to engine DONE line |
| Termination reason | parser `finish_reason` (length vs stop) plus extraction success flag |

## Execution model (maintainer, after stopping the development backend)

1. For each task: encode `prompt.txt` with the project tokenizer
   (`scripts/inference_tokenizer.py encode`), run the production engine in benchmark mode
   (greedy, no `--stop-eos`, `--max-new` from meta.json), capture the log.
2. Decode output token IDs to text; extract the candidate source file.
3. Run `scripts/coding-benchmark/evaluate_generated.py --task CB-XX --candidate <file>`:
   copies the candidate into a temp directory, runs the task pytest suite in a subprocess with
   timeout, records pass/fail per test.
4. Aggregate into `benchmarks/results/coding-benchmark/<timestamp>.json`.

The runner script `scripts/coding-benchmark/run_coding_benchmark.ps1` orchestrates steps 1-4
with preflight checks; it refuses to run while GPU memory is in use and never modifies the
production executable or model artifacts.

## Safety notes

- Generated code is treated as untrusted: evaluation runs in a subprocess with a timeout and a
  dedicated temporary working directory; tests themselves avoid network and filesystem writes
  outside `tmp_path`.
- No task requires GPU, external services, or model weights.
- Results must record the engine commit, model identifier and prompt token count for every run
  (research integrity rules).

## Current status

- Task definitions: prepared (this document + `benchmarks/coding/tasks/`).
- Evaluation infrastructure: prepared (`scripts/coding-benchmark/`).
- CPU-side test validation: pending first maintainer generation run.
- Baseline numbers: **none yet** — this suite has not been executed against the model.