"""Deterministic CPU-only tests for coding task CB-01 (top_k_frequencies).

Imports the candidate solution module from the environment variable
CB_SOLUTION_MODULE (a filesystem path set by the evaluation harness) and
verifies the required behavior without network, GPU or side effects.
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
    spec = importlib.util.spec_from_file_location("cb01_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


solution = _load_solution()
top_k_frequencies = solution.top_k_frequencies


def test_basic_counts_and_order():
    words = ["a", "b", "a", "c", "b", "a"]
    assert top_k_frequencies(words, 2) == [("a", 3), ("b", 2)]


def test_tie_break_lexicographic():
    words = ["beta", "alpha", "beta", "alpha", "gamma"]
    # alpha and beta tie at 2; gamma at 1. k=3 -> all, ordered by count then lex.
    assert top_k_frequencies(words, 3) == [("alpha", 2), ("beta", 2), ("gamma", 1)]


def test_k_larger_than_distinct():
    words = ["x", "y", "x"]
    assert top_k_frequencies(words, 10) == [("x", 2), ("y", 1)]


def test_empty_input():
    assert top_k_frequencies([], 5) == []


def test_k_one():
    words = ["b", "a", "b", "c"]
    assert top_k_frequencies(words, 1) == [("b", 2)]


def test_case_sensitive():
    words = ["A", "a", "A"]
    assert top_k_frequencies(words, 2) == [("A", 2), ("a", 1)]


def test_returns_list_of_pairs():
    result = top_k_frequencies(["q"], 1)
    assert isinstance(result, list)
    assert all(isinstance(item, tuple) and len(item) == 2 for item in result)