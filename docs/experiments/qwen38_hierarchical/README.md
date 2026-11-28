# Famille `qwen38_hierarchical`

Préfixe hiérarchique devant Qwen3.8-27B-NVFP4 gelé. Les trois variantes sont
des **presets** de `RunConfig`, pas des codebases séparées.

## Variantes

| Nom historique | Variante | Objectif | Statut |
|---|---|---|---|
| Stage A | `prefix_only` | entraîner encodeur + projecteur + séparateur | ✅ run de référence terminé |
| Stage B | `prefix_lora` | ajouter un LoRA décodeur sur les premiers layers | ✅ implémenté (run à lancer) |
| Stage C | `capacity_recon` | encodeur 2048 + warm-up reconstruction puis CE | ✅ pipeline supporté |

## Point d'entrée

```python
from optizip.presets import prefix_only, prefix_lora, capacity_recon
from optizip.run import run

run(prefix_only())
run(prefix_lora())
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

## Reprise et extension (2 000 / 3 000 steps)

Le runner supporte `resume_from`. Il recharge les poids du préfixe et le
`step` depuis un bundle `checkpoint.pt` :

- si le checkpoint a été sauvegardé avec `save_optimizer=True`, l'état AdamW
  est restauré ;
- le scheduler est **recréé sur le nouvel horizon** et positionné au step
  repris (pas de reprise bit-exacte de l'ancien cosine) ;
- le DataLoader repart du début : il n'y a pas d'état de sampler. Ce n'est donc
  pas une reprise bit-exacte du flux de données.

Le run `mid_channels=2048` en cours a été lancé avec `save_optimizer=False` :
sa reprise sera donc « warm » (poids + step, optimiseur neuf). Pour une reprise
avec l'état optimiseur, utiliser `save_optimizer=True` (défaut du `RunConfig`).

Config prête pour 2 000 steps :

```bash
learning/.venv-learning/bin/python -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/prefix_only_mid2048_2000.json
```

Prolongation du run 5120 (1 000 → 3 000 steps, +2 000) :

```bash
learning/.venv-learning/bin/python -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/prefix_only_mid5120_3000.json
```

Pour un autre horizon, copier ce JSON et changer `phases[0].max_steps`,
`run_name` et `output_dir`.

Équivalent Python :

```python
from dataclasses import replace
from optizip.presets import prefix_only
from optizip.train import Phase
from optizip.run import run

config = replace(
    prefix_only(),
    mid_channels=2048,
    resume_from=".../lm_8x_mid2048/checkpoint.pt",
    save_optimizer=True,
    output_dir=".../lm_8x_mid2048_2000",
    phases=(Phase(name="lm", objective="continuation", max_steps=2000),),
)
run(config)
```

Utiliser le bundle `checkpoint.pt` (il contient le step), pas
`compressor_final.pt` (format legacy sans step). `strict_spec=True` empêche de
charger un encodeur 1024 dans un encodeur 2048.

## Comparer les PPL intermédiaires

```bash
make compare-ppl     # 1024 (train.log) vs 2048 vs 5120 (metrics.jsonl)
make backfill-1024   # reconstruit un metrics.jsonl pour le run 1024
```


Checkpoints : `prefix_only/outputs/lm_8x_run1/` (format bundle + legacy
`compressor_final.pt`).

## Lignée des checkpoints

```text
prefix_only (8×, 1024) ──> prefix_lora (init_from = prefix_only/checkpoint.pt)
capacity_recon (2048)  ──> phase recon ──> phase lm
```

- `prefix_lora` doit partir d'un checkpoint `prefix_only` de même spec.
- Le prefix et le LoRA sont sauvegardés ensemble dans le bundle, et les
  adapters seuls dans `lora_adapters.pt` / `lora_adapters_final.pt`; pour
  évaluer le prefix seul, recharger le bundle avec `lora=false`.
- `capacity_recon` change la capacité de l'encodeur : on ne peut pas charger
  l'encodeur d'un run 1024 dans un run 2048. Démarrer à zéro (ou ne charger
  que le projecteur) ; `strict_spec=True` refuse le mélange.

## Notes

- Le backbone est chargé **déquantifié** (`run_compressed=False`) : ~54 Go BF16,
  pas besoin des kernels vLLM.
- Le GPU bf16 n'est pas bit-exact : les smoke tests GPU utilisent une tolérance.
- Les documents `prefix_only_plan.md` et `progress.md` sont historiques ; les
  noms « Stage A/B/C » y sont conservés avec la correspondance ci-dessus.
