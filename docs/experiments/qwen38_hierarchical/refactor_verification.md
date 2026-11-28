# Vérification du refactor (2026-11-28)

Objectif : prouver que le passage au noyau `src/optizip` et au runner unifié
n'a pas changé les résultats du modèle réel.

## Protocole

- Checkpoint historique :
  `prefix_only/outputs/lm_8x_run1/compressor_final.pt`
- Données : `/shared/articles_part_b.jsonl`, 50 batches, `seed=0`
- Contexte 1024 / continuation 128, encodeur 3 blocs, bottleneck 1024
- Évaluation par le nouveau runner : `mode="eval"`, `init_from=<legacy ckpt>`
- Référence : `prefix_only/outputs/eval_run1.json` (même checkpoint, même
  protocole, produit avant le refactor)

## Résultat

Correspondance **exacte** (mêmes NLL, PPL et nombre de tokens) :

| Mode | PPL (référence) | PPL (nouveau runner) |
|---|---:|---:|
| Contexte complet | 3,8869584142003086 | 3,8869584142003086 |
| Troncature | 4,850406423023331 | 4,850406423023331 |
| **Préfixe hiérarchique** | **7,818434752533042** | **7,818434752533042** |
| Mean-pool | 9,310043372700665 | 9,310043372700665 |

6 400 tokens de continuation évalués dans chaque mode.

## Reproductibilité

Le test est automatisé (marqué `gpu` + `slow`) :

```bash
make test-gpu
```

ou directement :

```bash
learning/.venv-learning/bin/python -m pytest -q -m gpu \
  tests/test_gpu_eval_regression.py
```

Les tests CPU (`make test-fast`) figent le comportement des briques
(blocs, encodeur, projecteur, préfixe, données, checkpoint, runner avec
backbone factice) sans charger le 27B.
