"""Compile every first-experiment Python file.

This is a cheap guard against broken moves/renames without importing heavy
dependencies (FastAPI, transformers, CUDA, etc.).
"""

from __future__ import annotations

import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXP1_DIRS = (
    "experiments/01_optical_adapter/training",
    "experiments/01_optical_adapter/inference",
    "experiments/01_optical_adapter/benchmarks",
    "data",
)


def _excluded(path: Path) -> bool:
    return any(
        part.startswith(".venv")
        or part in {"__pycache__", ".cache", "DeepSeek-OCR-2-weights"}
        for part in path.parts
    )


def test_first_experiment_compiles() -> None:
    compiled = 0
    for directory in EXP1_DIRS:
        root = ROOT / directory
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if _excluded(path):
                continue
            py_compile.compile(str(path), doraise=True)
            compiled += 1
    assert compiled > 0
