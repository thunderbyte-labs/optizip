# Stage A — Hierarchical encoder sur Qwen3.8-27B-NVFP4

Encodeur hiérarchique (conv résiduelles, longueur ÷2 par bloc) + projecteur
5120→5120 insérés entre `embed_tokens` et `layers[0]` de Qwen3.8-27B.
Le backbone est **gelé** ; seuls l'encodeur, le projecteur et le séparateur sont
entraînés.

## Fichiers

| Fichier | Rôle |
|---|---|
| `hierarchical.py` | `ResidualConvBlock`, `HierarchicalEncoder`, `Projector`, `HierarchicalCompressor` |
| `wrapper.py` | `load_backbone` (déquantifié) + `QwenHierarchicalLM` (CE de continuation) |
| `data.py` | streaming JSONL → fenêtres contexte/continuation |
| `train_lm.py` | entraînement de la CE de continuation contre le LM gelé |
| `eval.py` | PPL : compressé vs truncation / mean-pool / full |
| `spike_load.py` | M0 : validation du chargement et du forward |
| `test_hierarchical.py`, `test_wrapper.py` | tests unitaires (sans le 27B) |

## Environnement

```bash
VENV=~/Documents/optizip/learning/.venv-learning   # torch 2.13 cu130, transformers 5.14.1
bash experiments/03_qwen38_hierarchical/prefix_only/install.sh                            # ajoute compressed-tensors
```

## Commandes

```bash
cd ~/Documents/optizip

# 0. Spike de chargement (go/no-go)
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/spike_load.py --forward-only --seq-len 64

# 1. Test de pipeline (overfit 1 batch, ~50 steps)
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_lm.py \
  --n-blocks 2 --max-steps 50 --overfit-batches 1 \
  --context-tokens 512 --continuation-tokens 128 \
  --output-dir experiments/03_qwen38_hierarchical/prefix_only/outputs/overfit

# 2. Run court (8x, contexte 2048)
$VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_lm.py \
  --n-blocks 3 --max-steps 500 --context-tokens 2048 --continuation-tokens 256 \
  --batch-size 1 --grad-accum 8 --gradient-checkpointing \
  --data /shared/articles_part_a.jsonl \
  --output-dir experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_short

# 3. Évaluation vs baselines
for m in compressor truncation meanpool full; do
  $VENV/bin/python experiments/03_qwen38_hierarchical/prefix_only/eval.py --model <snapshot> --data <val.jsonl> \
    --mode $m --n-blocks 3 --checkpoint experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_short/compressor_final.pt \
    --output experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_$m.json
done
```

## Notes

- Le backbone est chargé **déquantifié** (`CompressedTensorsConfig(run_compressed=False)`) :
  ~54 Go BF16, forward en fallback torch pour GatedDeltaNet. Pas besoin des kernels
  NVFP4/FP8 de vLLM.
- À 5120 canaux, un bloc ≈ 210 M params (≈630 M pour 3 blocs). Utiliser
  `--mid-channels 1024` pour un encodeur bottleneck plus léger.
- Le projecteur a un skip résiduel et un second Linear initialisé à zéro :
  au départ, le préfixe compressé ≈ les embeddings d'entrée.
- `--gradient-checkpointing` est recommandé pour le backward à travers les 64 couches.
