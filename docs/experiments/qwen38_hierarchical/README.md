# Famille `qwen38_hierarchical`

Préfixe hiérarchique devant Qwen3.8-27B-NVFP4 gelé. Les trois variantes sont
des **presets** de `RunConfig`, pas des codebases séparées.

## Variantes

| Nom historique | Variante | Objectif | Statut |
|---|---|---|---|
| Stage A | `prefix_only` | entraîner encodeur + projecteur + séparateur | ✅ run de référence terminé |
| Stage B | `prefix_lora` | ajouter un LoRA décodeur sur les premiers layers | 🟡 seam prêt, LoRA à implémenter |
| Stage C | `capacity_recon` | encodeur 2048 + warm-up reconstruction puis CE | ✅ pipeline supporté |

## Point d'entrée

```python
from optizip.presets import prefix_only, prefix_lora, capacity_recon
from optizip.run import run

run(prefix_only())
# run(prefix_lora())      # NotImplementedError tant que LoRA n'est pas codé
run(capacity_recon())
```

Ou en CLI :

```bash
learning/.venv-learning/bin/python -m optizip.run --preset prefix_only --dry-run
learning/.venv-learning/bin/python -m optizip.run --config experiments/03_qwen38_hierarchical/configs/prefix_only.json
```

Tous les paramètres sont documentés dans `optizip/train/recipe.py` (`RunConfig`)
et `docs/conventions.md`.

## Résultats de référence (`prefix_only`)

Run 8×, bottleneck 1024, contexte 1024, continuation 128, 1 000 steps :

| Mode | PPL |
|---|---:|
| Contexte complet | 3,89 |
| Troncature (129 tokens) | 4,85 |
| **Préfixe hiérarchique** | **7,82** |
| Mean-pool | 9,31 |

Détails et journal : [`prefix_only.md`](prefix_only.md),
[`progress.md`](progress.md). Vérification de non-régression du refactor sur
le 27B : [`refactor_verification.md`](refactor_verification.md).

Checkpoints : `prefix_only/outputs/lm_8x_run1/` (format bundle + legacy
`compressor_final.pt`).

## Lignée des checkpoints

```text
prefix_only (8×, 1024) ──> prefix_lora (init_from = prefix_only/checkpoint.pt)
capacity_recon (2048)  ──> phase recon ──> phase lm
```

- `prefix_lora` doit partir d'un checkpoint `prefix_only` de même spec.
- `capacity_recon` change la capacité de l'encodeur : on ne peut pas charger
  l'encodeur d'un run 1024 dans un run 2048. Démarrer à zéro (ou ne charger
  que le projecteur) ; `strict_spec=True` refuse le mélange.

## Notes

- Le backbone est chargé **déquantifié** (`run_compressed=False`) : ~54 Go BF16,
  pas besoin des kernels vLLM.
- Le GPU bf16 n'est pas bit-exact : les smoke tests GPU utilisent une tolérance.
- Les documents `prefix_only_plan.md` et `progress.md` sont historiques ; les
  noms « Stage A/B/C » y sont conservés avec la correspondance ci-dessus.
