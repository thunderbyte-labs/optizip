# Prefix-only (ex-Stage A)

Encodeur hiérarchique (convs résiduelles, longueur ÷2 par bloc) + projecteur
5120→5120 + séparateur, insérés entre `embed_tokens` et `layers[0]` de
Qwen3.8-27B. Le backbone est **gelé** ; seuls ces modules sont entraînés.

Le code de production vit désormais dans `src/optizip/` ; ce dossier conserve
les scripts historiques et les runs.

## Runner unifié (recommandé)

```bash
learning/.venv-learning/bin/python -m optizip.run --preset prefix_only
# équivalent Python :
python - <<'PY'
from optizip.presets import prefix_only
from optizip.run import run
run(prefix_only())
PY
```

Config JSON : `experiments/03_qwen38_hierarchical/configs/prefix_only.json`.

## Scripts historiques (Stage A)

```bash
VENV=~/Documents/optizip/learning/.venv-learning

# 0. Spike de chargement (go/no-go)
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/spike_load.py --forward-only --seq-len 64

# 1. Test de pipeline (overfit 1 batch)
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_lm.py \
  --n-blocks 2 --max-steps 50 --overfit-batches 1 \
  --context-tokens 512 --continuation-tokens 128 \
  --output-dir experiments/03_qwen38_hierarchical/prefix_only/outputs/overfit

# 2. Run 8x
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_lm.py \
  --n-blocks 3 --mid-channels 1024 --max-steps 1000 \
  --context-tokens 1024 --continuation-tokens 128 \
  --batch-size 1 --grad-accum 4 --gradient-checkpointing \
  --data /shared/articles_part_a.jsonl --val-data /shared/articles_part_b.jsonl \
  --output-dir experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1

# 3. Évaluation vs baselines
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/eval.py \
  --model <snapshot> --data /shared/articles_part_b.jsonl --mode all \
  --n-blocks 3 --mid-channels 1024 \
  --checkpoint experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/compressor_final.pt \
  --context-tokens 1024 --continuation-tokens 128 \
  --max-batches 50 --take 50 \
  --output experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_run1.json
```

## Fichiers historiques

| Fichier | Rôle |
|---|---|
| `hierarchical.py` | shim de compatibilité vers `optizip.compression` |
| `wrapper.py` | shim vers `optizip.models` |
| `data.py` | shim vers `optizip.data` |
| `train_lm.py` | entraînement historique (Stage A) |
| `eval.py` | CLI d'évaluation historique |
| `spike_load.py` | validation du chargement/forward |
| `test_*.py` | tests unitaires historiques |

## Notes

- Backbone chargé **déquantifié** (`run_compressed=False`) : ~54 Go BF16.
- Le projecteur a un skip résiduel et un second Linear initialisé à zéro :
  au départ, le préfixe compressé ≈ les embeddings d'entrée.
- `--gradient-checkpointing` est recommandé pour le backward à travers 64 couches.
