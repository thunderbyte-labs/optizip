"""The frozen pre-refactor behavior must survive every refactor step."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.golden.cases import build_cases

GOLDEN = Path(__file__).resolve().parent / "golden" / "prefix_only_fast.json"


def _compare(actual, expected, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict, got {type(actual)!r}"
        assert set(actual) == set(expected), (
            f"{path}: keys differ; only-in-actual={sorted(set(actual) - set(expected))}, "
            f"only-in-golden={sorted(set(expected) - set(actual))}"
        )
        for key in expected:
            _compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected a list, got {type(actual)!r}"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _compare(actual_item, expected_item, f"{path}[{index}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), (
            f"{path}: expected a number, got {type(actual)!r}"
        )
        assert actual == pytest.approx(expected, rel=0, abs=1e-6), (
            f"{path}: {actual!r} != {expected!r}"
        )
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_prefix_only_behavior_is_frozen() -> None:
    assert GOLDEN.exists(), (
        f"missing {GOLDEN}; run `learning/.venv-learning/bin/python tests/golden/capture.py` "
        "on the pre-refactor code"
    )
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    actual = build_cases()
    _compare(actual, payload["cases"], "cases")
