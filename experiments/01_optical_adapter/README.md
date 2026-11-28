# Experiment 1 — Optical adapter (archived)

**Status: inconclusive / archived.** Kept for history and reference; not part of
the active `qwen38_hierarchical` family.

This experiment projected 896-d DeepSeek-OCR visual tokens into the Qwen
embedding space with a small `OpticalAdapter`:

```text
visual tokens (896) -> RMSNorm -> Linear -> SiLU -> Linear -> Qwen embeddings (2048)
```

The adapter itself now lives in the shared core:
`src/optizip/adapters/optical.py`.

## Layout

```text
experiments/01_optical_adapter/
├── training/     # phase 1 alignment + phase 2 teacher-forced generation
├── inference/    # FastAPI preprocessing microservice (prompt_embeds)
└── benchmarks/   # end-to-end checks against vLLM
```

Data-generation scripts remain under the shared `data/` directory
(`data/generate-causal-tokens/`, `data/text_image_dataset_builder.py`).

## Environment (legacy)

The old virtualenv is still at `learning/.venv-learning` on purpose; it is used
by the active prefix pipeline during the refactor. Do not move it. A dedicated
`envs/01-optical-adapter` will be created later.

## Notes

- Checkpoints historically live under `checkpoints/optical_adapter_phase*/`.
- The microservice reads `ADAPTER_CHECKPOINT` (default:
  `checkpoints/optical_adapter_phase1/adapter_final.pt`).
- `benchmarks/test_adapter_to_end.py` resolves the repository root by looking
  for `pyproject.toml`, so it keeps working from the new location.
