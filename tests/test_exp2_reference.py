"""Reference checks against the vendored bad-autoencoding code.

Only pure modules are imported here, so this test runs in the Stage A env too.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "projects" / "bad-autoencoding" / "training" / "validation.py"


def _load_validation():
    spec = importlib.util.spec_from_file_location("exp2_validation", VALIDATION)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conv1d_native_targets() -> None:
    validation = _load_validation()
    assert validation.compute_valid_conv1d_targets(1000) == [
        500,
        250,
        125,
        63,
        32,
        16,
        8,
        4,
        2,
        1,
    ]
    assert validation.compute_valid_conv1d_targets(512) == [
        256,
        128,
        64,
        32,
        16,
        8,
        4,
        2,
        1,
    ]


def test_stage_a_encoder_matches_exp2_targets() -> None:
    validation = _load_validation()
    stage_a = ROOT / "stage_a"
    if str(stage_a) not in sys.path:
        sys.path.insert(0, str(stage_a))
    from hierarchical import HierarchicalEncoder

    for n_blocks, target in enumerate(
        validation.compute_valid_conv1d_targets(1000), start=1
    ):
        assert HierarchicalEncoder.output_length(1000, n_blocks) == target
