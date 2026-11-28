#!/usr/bin/env python3
"""Capture the current prefix-only behavior into `prefix_only_fast.json`.

Run this **before** any refactor, with the prefix-only environment:

    learning/.venv-learning/bin/python tests/golden/capture.py
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.golden.cases import build_cases  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "prefix_only_fast.json"


def main() -> int:
    payload = {
        "meta": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "note": (
                "Frozen pre-refactor behavior. Regenerate only for intentional "
                "behavior changes, and review the diff."
            ),
        },
        "cases": build_cases(),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
