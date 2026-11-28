#!/usr/bin/env bash
# Installe les dépendances Stage A dans le venv existant.
set -euo pipefail

VENV="${VENV:-$HOME/Documents/optizip/learning/.venv-learning}"

echo "[prefix_only] venv: $VENV"
"$VENV/bin/python" - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
PY

"$VENV/bin/pip" install -r "$(dirname "$0")/requirements.txt"
echo "[prefix_only] OK"
