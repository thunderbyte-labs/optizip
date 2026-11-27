"""Deprecated compatibility shim; import :mod:`optizip.models` instead."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from optizip.models import *  # noqa: E402,F401,F403
from optizip.models import __all__ as __all__  # noqa: E402
