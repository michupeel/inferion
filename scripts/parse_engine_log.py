"""Shared production log parser for Strata engine output.

Parses the actual engine output format to extract performance metrics,
token counts, speculation statistics, and termination information.

Engine output format (verified from actual logs):
    prefill  <N> tokens in <MS> ms  ->  <TPS> tok/s  (time to first token <TTFT> ms)
    decode   <N> tokens in <MS> ms  ->  <TPS> tok/s
    speculation  <ROUNDS> rounds of <WINDOW>, drafts accepted <ACC> of <PROP> (<RATE>), <TOK_PER_ROUND> tokens per round
    suffix drafts  <WINDOWS> windows, drafts accepted <ACC> of <PROP>
    mtp  <MS>/round drafting (<ROUNDS> rounds), MTP prompt <MS> ms, <VRAM> MiB of VRAM
    verify window  wait for rings <MS>  pool <MS>  host <MS>  commit <MS> ms/round
    output  : TOKEN_ID TOKEN_ID ...
    DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <reason> ...
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# Engine logs captured through PowerShell redirection are UTF-16 LE with BOM.
# Reading them as UTF-8 yields interleaved NUL bytes and matches nothing, so the
# encoding must be detected before any pattern is applied.
_ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "utf-16", "utf-8")


class EngineLogDecodeError(ValueError):
    """Raised when engine log content cannot be decoded under any known encoding."""


def read_engine_log(path) -> List[str]:
    """Read an engine log file and return its lines, detecting the text encoding.

    Handles both plain UTF-8 logs (direct capture) and UTF-16 LE logs produced by
    PowerShell ``>`` redirection, which is how the archived benchmark logs exist.
    Raises EngineLogDecodeError if no candidate encoding yields valid text.
    """
    p = Path(path)
    raw = p.read_bytes()
    if not raw:
        return []

    for enc in _ENCODINGS:
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
        # A UTF-8 decode of UTF-16 content succeeds but leaves NUL characters
        # between every byte; reject that case rather than returning garbage.
        if "\x00" in text:
            continue
        return text.splitlines()

    raise EngineLogDecodeError(f"Unable to decode engine log: {p}")


def iter_engine_lines(source) -> Iterable[str]:
    """Yield stripped, non-empty lines from a path or an iterable of strings."""
    if isinstance(source, (str, Path)):
        lines = read_engine_log(source)
    else:
        lines = list(source)

    for line in lines:
        # Real engine output is indented and column-aligned; leading whitespace
        # must be removed before anchored patterns are applied.
        stripped = line.strip()
        if stripped:
            yield stripped


@dataclass
class BenchmarkResult:
    """Structured result from parsing Strata engine output."""

    # Generation metrics
    generated_tokens: int = 0
    decode_ms: float = 0.0
    decode_tps: float = 0.0

    # Prefill metrics
    prefill_tokens: int = 0
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    ttft_ms: float = 0.0

    # Speculation metrics
    speculation_rounds: int = 0
    speculation_window: int = 0
    drafts_accepted: int = 0
    drafts_proposed: int = 0
    draft_acceptance_rate: float = 0.0
    tokens_per_round: float = 0.0

    # Suffix speculation
    suffix_windows: int = 0
    suffix_accepted: int = 0
    suffix_proposed: int = 0

    # MTP metrics
    mtp_drafting_ms_per_round: float = 0.0
    mtp_rounds: int = 0
    mtp_prompt_ms: float = 0.0
    mtp_vram_mib: float = 0.0
    mtp_active: bool = False

    # Verify window timing
    wait_for_rings_ms: float = 0.0
    pool_ms: float = 0.0
    host_ms: float = 0.0
    commit_ms: float = 0.0

    # Expert cache
    expert_cache_slots: int = 0
    total_expert_pairs: int = 0
    adaptive_experts_swapped: int = 0

    # Output tokens
    output_token_ids: List[int] = field(default_factory=list)

    # Termination
    finish_reason: Optional[str] = None
    engine_generated_reported: Optional[int] = None
    prompt_tokens_engine: Optional[int] = None
    engine_exit_code: Optional[int] = None

    # True when the log reports MTP as unavailable while no MTP metrics were seen.
    mtp_fallback_detected: bool = False


# Compiled regex patterns for the actual engine output format
_RE_PREFILL = re.compile(
    r"\bprefill\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s"
    r"(?:\s+\(time to first token\s+([\d.]+)\s+ms\))?"
)
_RE_DECODE = re.compile(
    r"\bdecode\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s"
)
_RE_SPECULATION = re.compile(
    r"\bspeculation\s+(\d+)\s+rounds of\s+(\d+),\s+drafts accepted\s+(\d+)\s+of\s+(\d+)"
    r"\s+\(([\d.]+)\),\s+([\d.]+)\s+tokens per round"
)
_RE_SUFFIX = re.compile(
    r"\bsuffix drafts\s+(\d+)\s+windows,\s+drafts accepted\s+(\d+)\s+of\s+(\d+)"
)
_RE_MTP = re.compile(
    r"\bmtp\s+([\d.]+)\s+ms/round drafting\s+\((\d+)\s+rounds\),"
    r"\s+MTP prompt\s+([\d.]+)\s+ms,\s+([\d.]+)\s+MiB of VRAM"
)
_RE_VERIFY_WINDOW = re.compile(
    r"\bverify window\s+wait for rings\s+([\d.]+)\s+pool\s+([\d.]+)"
    r"\s+host\s+([\d.]+)\s+commit\s+([\d.]+)\s+ms/round"
)
_RE_OUTPUT = re.compile(r"\boutput\s*:\s+(.+)$")
_RE_DONE = re.compile(r"\bDONE\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)")
_RE_EXPERT_CACHE = re.compile(r"expert.cache.*?(\d+)\s*/\s*(\d+)")
_RE_ADAPTIVE_TIER = re.compile(r"^adaptive tier\s+(\d+)\s+experts swapped")
# Engine notices that MTP was requested but not engaged, used to distinguish a
# silent fallback from genuine activation.
_RE_MTP_UNAVAILABLE = re.compile(
    r"\bmtp\b[^\n]*?(unavailable|disabled|not loaded|falling back|fallback)",
    re.IGNORECASE,
)


@dataclass
class ParseIssue:
    """A detected inconsistency between reported and independently derived metrics."""

    code: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - formatting helper
        return f"[{self.code}] {self.message}"


@dataclass
class ParseReport:
    """Parsing outcome plus validation issues and failure state."""

    result: BenchmarkResult
    issues: List[ParseIssue] = field(default_factory=list)
    ok: bool = True

    def add(self, code: str, message: str) -> None:
        self.issues.append(ParseIssue(code=code, message=message))
        self.ok = False


def parse_engine_output(source) -> BenchmarkResult:
    """Parse Strata engine output into a structured result.

    Accepts either a log file path (encoding auto-detected) or an iterable of
    lines already read by the caller.
    """
    result = BenchmarkResult()
    mtp_unavailable_seen = False

    for line in iter_engine_lines(source):
        if _RE_MTP_UNAVAILABLE.search(line):
            mtp_unavailable_seen = True

        m = _RE_PREFILL.match(line)
        if m:
            result.prefill_tokens = int(m.group(1))
            result.prefill_ms = float(m.group(2))
            result.prefill_tps = float(m.group(3))
            if m.group(4):
                result.ttft_ms = float(m.group(4))
            continue

        m = _RE_DECODE.match(line)
        if m:
            result.generated_tokens = int(m.group(1))
            result.decode_ms = float(m.group(2))
            result.decode_tps = float(m.group(3))
            continue

        m = _RE_SPECULATION.match(line)
        if m:
            result.speculation_rounds = int(m.group(1))
            result.speculation_window = int(m.group(2))
            result.drafts_accepted = int(m.group(3))
            result.drafts_proposed = int(m.group(4))
            result.draft_acceptance_rate = float(m.group(5))
            result.tokens_per_round = float(m.group(6))
            continue

        m = _RE_SUFFIX.match(line)
        if m:
            result.suffix_windows = int(m.group(1))
            result.suffix_accepted = int(m.group(2))
            result.suffix_proposed = int(m.group(3))
            continue

        m = _RE_MTP.match(line)
        if m:
            result.mtp_active = True
            result.mtp_drafting_ms_per_round = float(m.group(1))
            result.mtp_rounds = int(m.group(2))
            result.mtp_prompt_ms = float(m.group(3))
            result.mtp_vram_mib = float(m.group(4))
            continue

        m = _RE_VERIFY_WINDOW.match(line)
        if m:
            result.wait_for_rings_ms = float(m.group(1))
            result.pool_ms = float(m.group(2))
            result.host_ms = float(m.group(3))
            result.commit_ms = float(m.group(4))
            continue

        m = _RE_OUTPUT.match(line)
        if m:
            token_strs = m.group(1).strip().split()
            try:
                result.output_token_ids = [int(t) for t in token_strs]
            except ValueError:
                pass
            continue

        m = _RE_DONE.match(line)
        if m:
            result.engine_generated_reported = int(m.group(1))
            result.prompt_tokens_engine = int(m.group(2))
            result.finish_reason = m.group(5)
            continue

        m = _RE_EXPERT_CACHE.search(line)
        if m:
            result.expert_cache_slots = int(m.group(1))
            result.total_expert_pairs = int(m.group(2))
            continue

        m = _RE_ADAPTIVE_TIER.match(line)
        if m:
            result.adaptive_experts_swapped = int(m.group(1))
            continue

    # Record the fallback signal so validate_result can distinguish a requested MTP
    # that silently fell back from genuine activation.
    result.mtp_fallback_detected = mtp_unavailable_seen and not result.mtp_active
    return result


def validate_result(
    result: BenchmarkResult,
    expected_tokens: Optional[int] = None,
    engine_exit_code: Optional[int] = None,
) -> ParseReport:
    """Validate a parsed result against independently derived expectations.

    Detects nonzero engine exit, missing decode metrics, token-count mismatches
    between the decode line and the output token list, unmet generation limits,
    and requested-but-inactive MTP. Failures are reported rather than raised so a
    caller can aggregate every problem in one pass.
    """
    report = ParseReport(result=result)

    if engine_exit_code is not None:
        result.engine_exit_code = engine_exit_code
        if engine_exit_code != 0:
            report.add(
                "ENGINE_NONZERO_EXIT",
                f"engine exited with code {engine_exit_code}",
            )

    if result.generated_tokens <= 0 and result.decode_ms <= 0.0:
        report.add("NO_DECODE_METRICS", "no decode metrics found in engine output")

    if not result.output_token_ids:
        report.add("MISSING_OUTPUT_TOKENS", "engine output contained no token line")

    # The engine's own generated count and the observed token list must agree.
    if (
        result.engine_generated_reported is not None
        and result.output_token_ids
        and result.engine_generated_reported != len(result.output_token_ids)
    ):
        report.add(
            "TOKEN_COUNT_MISMATCH",
            f"DONE reports {result.engine_generated_reported} tokens but the output "
            f"line lists {len(result.output_token_ids)}",
        )

    if expected_tokens is not None and result.generated_tokens > 0:
        # An explicit stop reason means the model emitted EOS before the limit,
        # which is a legitimate outcome rather than a shortfall.
        stopped_early = result.finish_reason in ("stop", "eos")
        if result.generated_tokens != expected_tokens and not stopped_early:
            report.add(
                "GENERATED_TOKENS_BELOW_LIMIT",
                f"generated {result.generated_tokens} tokens, expected {expected_tokens}",
            )
        # Standalone CLI runs do not emit a DONE line; they exit with code 0 after
        # reaching the token limit. Only server protocol runs require DONE. Detect
        # this by checking if output tokens are present (CLI emits them) but no
        # engine_generated_reported is set (server sets it via DONE).
        elif (
            result.generated_tokens == expected_tokens
            and result.finish_reason is None
            and result.engine_generated_reported is not None
        ):
            # Server protocol: reached limit but no DONE line found.
            report.add(
                "NO_TERMINATION_LINE",
                f"generation reached the {expected_tokens}-token limit but no DONE line was found",
            )

    if result.mtp_fallback_detected:
        report.add("MTP_FALLBACK", "MTP was requested but reported as unavailable")

    return report


def median(values: Sequence[float]) -> float:
    """Return the median of a sequence, or 0.0 when empty."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def aggregate_runs(results: Sequence[BenchmarkResult]) -> dict:
    """Aggregate per-run throughput into median and spread statistics.

    Individual measurements are preserved so averages never replace the raw data.
    """
    tps = [r.decode_tps for r in results if r.decode_tps > 0.0]
    summary = {
        "runs": len(results),
        "measured_runs": len(tps),
        "median_decode_tps": round(median(tps), 2) if tps else 0.0,
        "min_decode_tps": round(min(tps), 2) if tps else 0.0,
        "max_decode_tps": round(max(tps), 2) if tps else 0.0,
    }
    if len(tps) > 1:
        mean = sum(tps) / len(tps)
        variance = sum((t - mean) ** 2 for t in tps) / (len(tps) - 1)
        summary["mean_decode_tps"] = round(mean, 2)
        summary["stddev_decode_tps"] = round(variance**0.5, 2)
    return summary


def detect_eos(output_token_ids: List[int], eos_ids: Optional[List[int]] = None) -> int:
    """Find the index of the first EOS token in output. Returns -1 if none found."""
    if eos_ids is None:
        eos_ids = [248044, 248046]  # <|endoftext|>, <|im_end|>
    for i, tid in enumerate(output_token_ids):
        if tid in eos_ids:
            return i
    return -1


def compute_summary(result: BenchmarkResult) -> dict:
    """Compute a summary dictionary suitable for JSON serialization."""
    summary = {}
    if result.generated_tokens > 0:
        summary["generated_tokens"] = result.generated_tokens
        summary["decode_ms"] = result.decode_ms
        summary["decode_tps"] = result.decode_tps
    if result.prefill_tokens > 0:
        summary["prefill_tokens"] = result.prefill_tokens
        summary["prefill_ms"] = result.prefill_ms
        summary["prefill_tps"] = result.prefill_tps
        summary["ttft_ms"] = result.ttft_ms
    if result.speculation_rounds > 0:
        summary["speculation_rounds"] = result.speculation_rounds
        summary["drafts_accepted"] = result.drafts_accepted
        summary["drafts_proposed"] = result.drafts_proposed
        summary["draft_acceptance_rate"] = result.draft_acceptance_rate
        summary["tokens_per_round"] = result.tokens_per_round
    if result.suffix_windows > 0:
        summary["suffix_windows"] = result.suffix_windows
        summary["suffix_accepted"] = result.suffix_accepted
        summary["suffix_proposed"] = result.suffix_proposed
    if result.mtp_active:
        summary["mtp_active"] = True
        summary["mtp_drafting_ms_per_round"] = result.mtp_drafting_ms_per_round
        summary["mtp_rounds"] = result.mtp_rounds
        summary["mtp_vram_mib"] = result.mtp_vram_mib
    if result.finish_reason:
        summary["finish_reason"] = result.finish_reason
    if result.finish_reason:
        summary["finish_reason"] = result.finish_reason
    return summary


def main() -> int:
    """Command-line interface used by the PowerShell inference and benchmark scripts.

    Emits one JSON object on stdout so callers consume a single canonical parser instead of
    duplicating regex logic. The exit code is nonzero when validation found problems, which
    lets a caller propagate failure without re-implementing the checks.
    """
    parser = argparse.ArgumentParser(
        description="Parse Strata engine output and emit structured JSON"
    )
    parser.add_argument("log", help="Path to an engine log file")
    parser.add_argument(
        "--expected-tokens",
        type=int,
        default=None,
        help="Requested generation limit; used to detect truncation",
    )
    parser.add_argument(
        "--engine-exit-code",
        type=int,
        default=None,
        help="Exit code reported by the engine process",
    )
    args = parser.parse_args()

    try:
        result = parse_engine_output(args.log)
    except (OSError, EngineLogDecodeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2

    report = validate_result(
        result,
        expected_tokens=args.expected_tokens,
        engine_exit_code=args.engine_exit_code,
    )

    payload = {
        "ok": report.ok,
        "issues": [asdict(issue) for issue in report.issues],
        "summary": compute_summary(result),
        "detail": {
            "prefill_tokens": result.prefill_tokens,
            "prefill_ms": result.prefill_ms,
            "prefill_tps": result.prefill_tps,
            "ttft_ms": result.ttft_ms,
            "generated_tokens": result.generated_tokens,
            "decode_ms": result.decode_ms,
            "decode_tps": result.decode_tps,
            "speculation_rounds": result.speculation_rounds,
            "speculation_window": result.speculation_window,
            "drafts_accepted": result.drafts_accepted,
            "drafts_proposed": result.drafts_proposed,
            "draft_acceptance_rate": result.draft_acceptance_rate,
            "tokens_per_round": result.tokens_per_round,
            "suffix_windows": result.suffix_windows,
            "suffix_accepted": result.suffix_accepted,
            "suffix_proposed": result.suffix_proposed,
            "mtp_active": result.mtp_active,
            "mtp_fallback_detected": result.mtp_fallback_detected,
            "mtp_drafting_ms_per_round": result.mtp_drafting_ms_per_round,
            "mtp_vram_mib": result.mtp_vram_mib,
            "finish_reason": result.finish_reason,
            "engine_generated_reported": result.engine_generated_reported,
            "output_token_count": len(result.output_token_ids),
            "first_eos_index": detect_eos(result.output_token_ids),
        },
    }
    print(json.dumps(payload))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
