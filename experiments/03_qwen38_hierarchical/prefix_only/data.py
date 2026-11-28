"""Deprecated compatibility shim; import :mod:`optizip.data` instead."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from optizip.data import *  # noqa: E402,F401,F403
from optizip.data import __all__ as __all__  # noqa: E402
