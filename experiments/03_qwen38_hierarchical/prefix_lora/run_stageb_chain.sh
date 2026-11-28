#!/usr/bin/env bash
# Stage B chain: short real-model smoke, full LoRA run, then prefix-only eval.
# Launched detached with setsid/nohup so it survives the terminal closing.
set -euo pipefail

cd /home/jules/Documents/optizip
PY="learning/.venv-learning/bin/python"

echo "=== Stage B chain start: $(date -u) ==="

echo "=== 1/3 smoke LoRA (10 steps): $(date -u) ==="
"$PY" -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/prefix_lora_smoke.json

echo "=== 2/3 full Stage B LoRA (2000 steps): $(date -u) ==="
"$PY" -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/prefix_lora.json

echo "=== 3/3 eval Stage B prefix without LoRA (50 batches, seed 42): $(date -u) ==="
"$PY" -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/eval_stageb_prefix_only.json

echo "=== Stage B chain done: $(date -u) ==="
