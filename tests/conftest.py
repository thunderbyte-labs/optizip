import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX_ONLY = ROOT / "experiments" / "03_qwen38_hierarchical" / "prefix_only"
for path in (ROOT, ROOT / "src", PREFIX_ONLY):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
