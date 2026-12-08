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

import re
from dataclasses import dataclass, field
from typing import List, Optional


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


# Compiled regex patterns for the actual engine output format
_RE_PREFILL = re.compile(
    r"^prefill\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s"
    r"(?:\s+\(time to first token\s+([\d.]+)\s+ms\))?"
)
_RE_DECODE = re.compile(
    r"^decode\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s"
)
_RE_SPECULATION = re.compile(
    r"^speculation\s+(\d+)\s+rounds of\s+(\d+),\s+drafts accepted\s+(\d+)\s+of\s+(\d+)"
    r"\s+\(([\d.]+)\),\s+([\d.]+)\s+tokens per round"
)
_RE_SUFFIX = re.compile(
    r"^suffix drafts\s+(\d+)\s+windows,\s+drafts accepted\s+(\d+)\s+of\s+(\d+)"
)
_RE_MTP = re.compile(
    r"^mtp\s+([\d.]+)\s+ms/round drafting\s+\((\d+)\s+rounds\),"
    r"\s+MTP prompt\s+([\d.]+)\s+ms,\s+([\d.]+)\s+MiB of VRAM"
)
_RE_VERIFY_WINDOW = re.compile(
    r"^verify window\s+wait for rings\s+([\d.]+)\s+pool\s+([\d.]+)"
    r"\s+host\s+([\d.]+)\s+commit\s+([\d.]+)\s+ms/round"
)
_RE_OUTPUT = re.compile(r"^output\s+:\s+(.+)$")
_RE_DONE = re.compile(r"^DONE\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\w+)")
_RE_EXPERT_CACHE = re.compile(r"expert.cache.*?(\d+)\s*/\s*(\d+)")
_RE_ADAPTIVE_TIER = re.compile(r"^adaptive tier\s+(\d+)\s+experts swapped")


def parse_engine_output(lines: List[str]) -> BenchmarkResult:
    """Parse Strata engine output lines into a structured result."""
    result = BenchmarkResult()

    for line in lines:
        line = line.strip()
        if not line:
            continue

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

    return result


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
    return summary