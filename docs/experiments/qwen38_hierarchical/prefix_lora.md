> **Nom historique :** Stage B. Variante `prefix_lora` (préparée, non implémentée).

# Prefix + LoRA — LoRA sur Qwen3.8-27B-NVFP4 (après Prefix-only)

## Objectif
Améliorer l’adaptation du décodeur aux représentations produites par le hierarchical encoder, **sans mode hybride**.

- On garde l’encodeur + projector déjà entraînés en Prefix-only.
- On ajoute un **LoRA** sur les premiers layers du Qwen3.8-27B.
- Le backbone reste gelé (poids NVFP4 / BF16 déquantifiés).
- On continue l’entraînement en CE de continuation.

But : réduire le gap actuel (hierarchical ~7.82 vs truncation 4.85).

## Cible LoRA recommandée

| Priorité | Cible | Rang | Modules | Commentaire |
|----------|-------|------|---------|-------------|
| **1 (recommandé)** | 4–8 premiers layers | 16–32 | `q_proj`, `k_proj`, `v_proj`, `o_proj` (+ éventuellement FFN) | Meilleur ratio gain / coût |
| 2 | Layers Gated Attention uniquement | 16–32 | Attention layers | Plus ciblé |
| 3 | Tous les layers | 8–16 | Attention + FFN | Plus lourd, à tester seulement si 1 et 2 stagnent |

**Point de départ conseillé** : LoRA rank 16 ou 32 sur les **6 premiers layers**.

## Étapes

### 1. Chargement
- Charger le backbone déquantifié (comme en Prefix-only).
- Charger le checkpoint Prefix-only (encoder + projector).
- Appliquer le LoRA uniquement sur les layers ciblés.
- Vérifier que seuls encoder + projector + LoRA ont `requires_grad=True`.

### 2. Entraînement
- Loss : CE de continuation (identique à Prefix-only).
- Optimiseur : AdamW
  - LR encoder + projector : 1e-5 à 5e-5 (plus bas qu’en Prefix-only)
  - LR LoRA : 1e-4
- Grad-accum : 4–8
- Durée cible : 2 000–5 000 steps (ou jusqu’à plateau de validation)

### 3. Évaluation
Comparer à budget de tokens égal :
- Hierarchical + LoRA
- Truncation
- Hierarchical Prefix-only (sans LoRA)
- Mean-pool
- Full context

## Attente réaliste
- Objectif court terme : PPL **5.5 – 6.5**
- Objectif ambitieux (avec encodeur plus large en parallèle) : se rapprocher de la troncature (~4.85)

## Notes techniques
- Le LoRA doit être compatible avec le mode déquantifié (BF16) utilisé en Prefix-only.
- Si tu passes par un framework qui supporte le LoRA sur NVFP4 natif (Axolotl, kernels custom, etc.), tu peux aussi tester en mode compressé, mais le chemin déquantifié est plus simple pour commencer.
- Sauvegarder séparément :
  - encoder + projector
  - adapters LoRA

## Ordre de travail suggéré
1. Implémenter le LoRA sur les 6 premiers layers (rank 16).
2. Relancer un run court (500–1000 steps) et évaluer.
3. Si le gain est net, allonger l’entraînement et/ou augmenter le rank.
4. En parallèle (optionnel) : tester un encodeur avec bottleneck 2048.

---

*Prefix + LoRA — LoRA après Prefix-only Hierarchical sur Qwen3.8-27B-NVFP4*
