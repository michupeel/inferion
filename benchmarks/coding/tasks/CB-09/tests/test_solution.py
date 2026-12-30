"""Deterministic CPU-only tests for coding task CB-09 (resolve_order).

Imports the candidate solution module from the environment variable
CB_SOLUTION_MODULE (a filesystem path set by the evaluation harness) and
verifies topological ordering, determinism and cycle detection.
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
    spec = importlib.util.spec_from_file_location("cb09_solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


solution = _load_solution()
resolve_order = solution.resolve_order
CycleError = solution.CycleError


def test_linear_chain():
    deps = {"b": ["a"], "c": ["b"]}
    assert resolve_order(deps) == ["a", "b", "c"]


def test_diamond():
    deps = {"d": ["b", "c"], "b": ["a"], "c": ["a"]}
    order = resolve_order(deps)
    assert order.index("a") < order.index("b")
    assert order.index("a") < order.index("c")
    assert order.index("b") < order.index("d")
    assert order.index("c") < order.index("d")


def test_independent_nodes_lexicographic():
    deps = {"z": [], "m": [], "a": []}
    assert resolve_order(deps) == ["a", "m", "z"]


def test_two_node_cycle():
    deps = {"a": ["b"], "b": ["a"]}
    with pytest.raises(CycleError):
        resolve_order(deps)


def test_self_loop():
    deps = {"a": ["a"]}
    with pytest.raises(CycleError):
        resolve_order(deps)


def test_empty_graph():
    assert resolve_order({}) == []


def test_duplicate_dependencies_tolerated():
    deps = {"b": ["a", "a"], "c": ["b"]}
    assert resolve_order(deps) == ["a", "b", "c"]


def test_all_nodes_present():
    deps = {"b": ["a"], "c": ["a", "b"], "d": []}
    order = resolve_order(deps)
    assert sorted(order) == ["a", "b", "c", "d"]