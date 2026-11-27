"""Deprecated compatibility shim.

The implementation now lives in :mod:`optizip.compression`.  Stage A scripts
still import this module during the transition; new code should import
``optizip.compression`` directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from optizip.compression import *  # noqa: E402,F401,F403
from optizip.compression import __all__ as __all__  # noqa: E402
