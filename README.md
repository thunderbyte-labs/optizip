# OptiZip

Compression de contexte par **préfixe continu** : un encodeur hiérarchique
transforme des embeddings de contexte en quelques tokens continus, injectés
devant un LM gelé.

Ce dépôt est un monorepo qui regroupe trois expériences et un noyau partagé.

## État des expériences

| # | Expérience | Statut | Entrée |
|---|---|---|---|
| 01 | Optical adapter (DeepSeek-OCR 896 → Qwen) | ❌ non concluant, archivé | [`experiments/01_optical_adapter/`](experiments/01_optical_adapter/) |
| 02 | Reproduction *Bad Autoencoding* | ✅ référence figée | [`experiments/02_bad_autoencoding/`](experiments/02_bad_autoencoding/) · [`UPSTREAM.md`](experiments/02_bad_autoencoding/UPSTREAM.md) |
| 03 | Préfixe hiérarchique Qwen3.8-27B-NVFP4 | 🟡 actif | [`experiments/03_qwen38_hierarchical/`](experiments/03_qwen38_hierarchical/) |

### Famille active : `qwen38_hierarchical`

Trois variantes, **un seul** point d'entrée `run_experiment` :

| Nom historique | Variante | Ce qui est entraîné |
|---|---|---|
| Stage A | `prefix_only` | encodeur + projecteur + séparateur, LM gelé |
| Stage B | `prefix_lora` | idem + LoRA décodeur (préparé, pas encore implémenté) |
| Stage C | `capacity_recon` | encodeur plus large + warm-up reconstruction, puis CE |

Résultat de référence (`prefix_only`, 8×, bottleneck 1024, 1 000 steps) :
PPL **7,82** contre **4,85** (troncature), **9,31** (mean-pool), **3,89**
(contexte complet). Détails : [`docs/experiments/qwen38_hierarchical/`](docs/experiments/qwen38_hierarchical/).

## Démarrage rapide

```bash
# Tests rapides (CPU, pas de 27B) + tests de la reproduction
make verify

# Les trois variantes sont des presets du même runner
learning/.venv-learning/bin/python -m optizip.run --preset prefix_only --dry-run
learning/.venv-learning/bin/python -m optizip.run --config experiments/03_qwen38_hierarchical/configs/capacity_recon.json

# En Python
from optizip.presets import prefix_only
from optizip.run import run
result = run(prefix_only())
```

Le venv actif pendant le refactor est `learning/.venv-learning`
(torch 2.13 + CUDA 13, transformers 5.14, `compressed-tensors`, `pytest`).
La reproduction exp. 2 garde son propre `.venv` (transformers 4.46) ; les
environnements par famille seront déplacés sous `envs/` plus tard.

## Arborescence

```text
src/optizip/                 # noyau partagé (compression, data, models, eval, train/presets)
experiments/
├── 01_optical_adapter/      # exp. 1 archivée
├── 02_bad_autoencoding/     # reproduction upstream + patches locaux (figée)
└── 03_qwen38_hierarchical/
    ├── configs/             # presets JSON A/B/C
    ├── prefix_only/         # code historique Stage A + runs
    ├── prefix_lora/         # préparation Stage B
    └── capacity_recon/      # préparation Stage C
docs/                        # conventions + documents d'expériences
tests/                       # tests rapides + goldens de non-régression
data/ · checkpoints/         # emplacements partagés (externes)
artifacts/                   # sorties lourdes (gitignorées)
```

## Tests

- `make test-fast` : tests CPU (goldens, blocs, données, runner avec backbone factice).
- `make test-exp2` : tests de la reproduction `bad-autoencoding`.
- `make verify` : les deux.
- `make test-gpu` : réservé aux smoke tests 27B (à venir).

Les goldens `tests/golden/stage_a_fast.json` figent le comportement d'avant le
refactor. Toute modification intentionnelle doit être justifiée et le golden
régénéré dans un commit séparé.

## Documentation

- [`docs/index.md`](docs/index.md)
- [`docs/conventions.md`](docs/conventions.md)
- [`docs/tests_report.md`](docs/tests_report.md)
- [`docs/experiments/qwen38_hierarchical/README.md`](docs/experiments/qwen38_hierarchical/README.md)
- [`experiments/README.md`](experiments/README.md)

## Licence

MIT. La reproduction `bad-autoencoding` conserve sa licence upstream ; les
poids DeepSeek-OCR ont leur propre licence.
