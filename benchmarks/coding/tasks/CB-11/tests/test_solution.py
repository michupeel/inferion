"""Deterministic CPU-only tests for coding task CB-11 (merge_intervals).

Imports the candidate solution module from the environment variable
CB_SOLUTION_MODULE (a filesystem path set by the evaluation harness) and
verifies inclusive-interval merging semantics.
"""

import importlib.util
import os
from pathlib import Path

import pytest


def _load_solution():
    module_path = os.environ.get("CB_SOLUTION_MODULE")
    assert module_path, "CB_SOLUTION_MODULE must point at the candidate solution file"
    path = Path(module_path)
    assert path.exists(), f"candidate solution not found: {path}"
    spec = importlib.util.spec_from_file_location("cb11_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


solution = _load_solution()
merge_intervals = solution.merge_intervals


def test_disjoint_separate():
    assert merge_intervals([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]


def test_overlapping_merge():
    assert merge_intervals([(1, 5), (2, 3)]) == [(1, 5)]


def test_touching_merge():
    # Inclusive intervals: (1,3) and (3,5) share point 3 and must merge.
    assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]


def test_nested():
    assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]


def test_unsorted_input():
    assert merge_intervals([(4, 5), (1, 2), (2, 3)]) == [(1, 3), (4, 5)]


def test_empty():
    assert merge_intervals([]) == []


def test_single():
    assert merge_intervals([(7, 7)]) == [(7, 7)]


def test_chain_merge():
    result = merge_intervals([(1, 2), (2, 3), (3, 4), (8, 9)])
    assert result == [(1, 4), (8, 9)]


def test_input_not_mutated():
    original = [(3, 4), (1, 2)]
    copy = list(original)
    merge_intervals(original)
    assert original == copy