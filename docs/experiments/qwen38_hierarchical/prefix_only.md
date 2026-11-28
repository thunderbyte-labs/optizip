> **Nom historique :** Stage A. Variante `prefix_only` de la famille `qwen38_hierarchical`.

# Prefix-only — Hierarchical Encoder sur Qwen3.8-27B-NVFP4

## Objectif
Ajouter un **hierarchical encoder** (blocs conv résiduels qui halvent la longueur de séquence) **après les embeddings** et **avant le premier layer** de `unsloth/Qwen3.8-27B-NVFP4`.

- Qwen3.8-27B reste **entièrement gelé**.
- On entraîne uniquement :
  - le hierarchical encoder
  - le projector (vers hidden size 5120)
  - éventuellement un token séparateur appris

But : obtenir un modèle qui se comporte comme Qwen3.8 sur du contexte compressé, avec un budget de tokens visuels/continus << tokens BPE originaux.

## Prérequis

### Repos à ouvrir
- `optizip` (repo principal)
- `vllm-configs` (config qui lance déjà Qwen 3.8 27B NVFP4 sur le DGX Spark)

### Environnement
- DGX Spark (GB10)
- vLLM fonctionnel avec `unsloth/Qwen3.8-27B-NVFP4`
- PyTorch + transformers + flash-linear-attention (pour Gated DeltaNet)

## Architecture cible

```text
input_ids
  → embed_tokens (5120-d, gelé)
  → HierarchicalEncoder (entraîné)
  → Projector (5120 → 5120 ou dim interne → 5120, entraîné)
  → [separator token] (optionnel)
  → layers[0] ... layers[63]  (gelés, NVFP4)
```

### Hierarchical Encoder (référence papier Bad Autoencoding)
- Empilement de blocs résiduels qui **divisent la longueur par 2** à chaque bloc.
- Chaque bloc : Conv1D + GroupNorm + GELU + skip (avg pool).
- Nombre de blocs choisi selon le ratio de compression visé (ex. 3 blocs ≈ 8×).

### Projector
Recommandé (simple et stable) :
```python
RMSNorm → Linear(5120, 5120) → SiLU → Linear(5120, 5120)
```
(ou version plus légère si besoin)

## Étapes d’implémentation

### 1. Squelette du modèle
- Charger `unsloth/Qwen3.8-27B-NVFP4` via transformers (ou wrapper vLLM offline si nécessaire).
- Intercepter la sortie de `embed_tokens`.
- Insérer HierarchicalEncoder + Projector.
- Geler **tous** les paramètres du modèle Qwen (`requires_grad = False`).
- Ne laisser `requires_grad = True` que sur l’encoder + projector (+ separator si utilisé).

### 2. Forward
- Le forward doit rester compatible avec le reste du modèle (attention mask, position ids, etc.).
- Les tokens compressés sont traités comme des embeddings continus normaux par les layers suivants.

### 3. Loss
Deux options (commencer par la première) :
- **Continuation CE** (recommandé) : loss uniquement sur les tokens de continuation après le préfixe compressé.
- Reconstruction (optionnel en Prefix-only) : CE pour recoller le texte original.

### 4. Données
- Segments de texte (Wikipedia, FineWiki, ou données internes).
- Format : contexte long → tokens compressés + continuation.
- Commencer avec des longueurs modestes (2k–8k tokens originaux).

### 5. Entraînement
- Optimiseur : AdamW
- LR : 1e-4 sur encoder + projector
- Batch size : 1–4 (selon longueur)
- Gradient checkpointing activé
- Precision : BF16 pour les modules entraînés

## Évaluation
- Perplexité de continuation à budget de tokens égal vs :
  - Truncation baseline
  - Mean pooling simple
- Comparer à différents ratios de compression (4×, 8×, 16×).

## Estimation de temps (DGX Spark)

| Phase | Durée estimée |
|-------|---------------|
| Implémentation + debug forward | 0.5 – 1 jour |
| Prefix-only (1 epoch sur ~100–500M tokens) | 4 – 12 heures |
| Évaluation complète | 1 – 3 heures |

**Total réaliste pour un premier Prefix-only utilisable : 1 à 2 jours.**

Le goulot d’étranglement n’est pas le 27B (gelé + NVFP4), mais la qualité des données et le nombre d’itérations nécessaires pour que le hierarchical encodeur apprenne des représentations utiles.

## Notes importantes
- Ne pas essayer de backpropager dans les poids NVFP4.
- Garder le même tokenizer et le même chat template que la config vLLM existante.
- Sauvegarder régulièrement les checkpoints de l’encoder + projector uniquement (très légers).

## Prochaines étapes possibles (hors Prefix-only)
- Prefix + LoRA : LoRA sur les 4–8 premiers layers (possible sur NVFP4 avec kernels adaptés).
- Fusion / export pour inference pure.
- Comparaison avec DeepEncoder V2 (OptiZip).

---

*Fichier généré pour OpenCode — Prefix-only Hierarchical sur Qwen3.8-27B-NVFP4*
