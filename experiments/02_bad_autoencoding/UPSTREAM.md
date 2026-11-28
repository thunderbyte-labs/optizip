# Provenance — bad-autoencoding reproduction

This directory is a **vendored snapshot** of the upstream paper repository plus
local reproduction work. It is intentionally kept as-is: it is a frozen
reference with its own dependency stack, not a variant of the active
`qwen38_hierarchical` runner.

## Upstream

| Field | Value |
|---|---|
| Repository | https://github.com/ivnle/bad-autoencoding |
| Upstream commit | `692a52a` |
| Import commit in this repo | `9ce3a7d` — `chore: import bad-autoencoding snapshot (ivnle/bad-autoencoding @ 692a52a)` |
| Paper | *Optical Context Compression Is Just (Bad) Autoencoding* (arXiv 2512.03643) |
| License | MIT (upstream); DeepSeek-OCR weights have their own license |

## Local work added after the import

The snapshot is **not pristine** anymore. Local additions/modifications include:

- `scripts/reproduce_plan1/` — GB10 setup, run wrappers, result extraction,
  bootstrap estimator, report generator, GPU doctor.
- `train_fsdp.py` — multi-GPU FSDP training for the vision regime.
- `tests/` — attention fallback, paper-metric estimator, GPU doctor,
  per-sample NLL.
- `vendor/deepseek_ocr_2/` — DeepSeek-OCR-2 support (modeling, tokenizer,
  config).
- Modifications in `train.py`, `trainers/`, `training/`, and `uv.lock`
  (eager-attention fallback, CUDA 13 / GB10 support, checkpoint/validation
  fixes, per-sample NLL reporting).
- Reports/plans: `PLAN_1_VERIFICATION.md`, `plan-recover-20261024.md`,
  `REPORT_VISION_TINY_OCR2.md`, `OCR-2-768-6.7c.md`, `reports/`.

Inspect the exact delta against the import commit with:

```bash
git diff --stat 9ce3a7d..HEAD -- experiments/02_bad_autoencoding
```

A future cleanup can split this into `upstream/`, `local/` and `patches/`.
For now, `UPSTREAM.md` is the provenance record and the directory is moved as
a whole to avoid breaking imports, `uv` and the reproduction scripts.

## Environment

The environment is deliberately separate from the active prefix pipeline:

- Python 3.12, `torch==2.13.0+cu130`, `transformers==4.46.3`
- managed by `uv` (`pyproject.toml`, `uv.lock`)

The existing `.venv` moved with this directory. Console-script shebangs are
absolute, so invoke tools through the interpreter:

```bash
cd experiments/02_bad_autoencoding
.venv/bin/python -m pytest -q
```

If the environment needs to be recreated:

```bash
cd experiments/02_bad_autoencoding
uv sync
```

## Data and outputs

- The 102 GB of training outputs live in `outputs/` and are gitignored.
- Training data paths are configured by the reproduction scripts (see
  `scripts/reproduce_plan1/README.md`); they are not stored in git.
- The shared `data/` and `checkpoints/` symlinks at the repository root remain
  the common locations for external data.

## Running the reproduction

```bash
cd experiments/02_bad_autoencoding
# example: smoke run
bash scripts/reproduce_plan1/01_smoke_conv1d.sh
# full PLAN_1
bash scripts/reproduce_plan1/run_all.sh
```

See `scripts/reproduce_plan1/README.md` for details.
