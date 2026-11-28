> **Nom historique :** Stage B. Variante `prefix_lora` (implémentée).

# Prefix + LoRA — LoRA sur Qwen3.8-27B-NVFP4 (après Prefix-only)

## Objectif
Améliorer l’adaptation du décodeur aux représentations produites par le
hierarchical encoder, **sans mode hybride**.

- On garde l’encodeur + projector déjà entraînés en Prefix-only.
- On ajoute un **LoRA** sur les premières couches du Qwen3.8-27B.
- Le backbone reste gelé (poids NVFP4 / BF16 déquantifiés).
- On continue l’entraînement en CE de continuation.

But : réduire le gap actuel (hierarchical ~7,6–7,8 vs troncature 4,85).

## Cible LoRA (adaptée à l’attention hybride)

Qwen3.8 n’est pas un transformer uniforme : `layer_types` alterne
3 couches `linear_attention` puis 1 `full_attention`.

| Couches | Type | Modules ciblés |
|---|---|---|
| 0, 1, 2, 4, 5 | `linear_attention` | `in_proj_qkv`, `in_proj_z`, `out_proj` |
| 3 | `full_attention` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |

Configuration de départ : **6 premières couches**, rang 16, alpha 32 →
**19 modules LoRA**, backbone gelé. Le ciblage se fait par index de couche et
par suffixe de module (`AdapterSpec`).

## Étapes

### 1. Chargement
- Charger le backbone déquantifié (comme en Prefix-only).
- Charger le checkpoint Prefix-only (`init_from`, même spec 5120).
- Appliquer le LoRA uniquement sur les couches ciblées (`B=0` à l’init).
- Vérifier que seuls encoder + projector + LoRA ont `requires_grad=True`.

### 2. Entraînement
- Loss : CE de continuation (identique à Prefix-only).
- Optimiseur : AdamW
  - LR encoder + projector : `1e-5`
  - LR LoRA : `1e-4`
- Grad-accum : 4 (8 possible si le signal est trop bruité)
- Durée cible : 2 000 steps (puis extension si le gain continue)

### 3. Évaluation
Même protocole que la Stage A :
- évals intermédiaires 8 batches, `seed=42` (comparables 1024/2048/5120) ;
- éval finale 50 batches, `seed=0` (comparables à `eval_run1.json`).

Comparer :
- Hierarchical + LoRA
- Hierarchical sans LoRA (même prefix Stage B, adapters désactivés)
- Hierarchical Prefix-only (Stage A)
- Truncation / mean-pool / full context

## Fichiers
- Config : `experiments/03_qwen38_hierarchical/configs/prefix_lora.json`
- Sorties : `experiments/03_qwen38_hierarchical/prefix_lora/outputs/`
- Adapters séparés : `lora_adapters.pt` (dernier) et
  `lora_adapters_final.pt` (fin de run) ; le bundle `checkpoint.pt` contient
  aussi `components["lora"]` pour une reprise directe.

## Attente réaliste
- Objectif court terme : PPL **5.5 – 6.5**
- Objectif ambitieux : se rapprocher de la troncature (~4.85)

## Notes techniques
- Le LoRA est compatible avec le chemin déquantifié (BF16).
- Les poids du backbone restent gelés ; seuls les paramètres `lora_A` /
  `lora_B` sont entraînés.
- Si le LoRA sur `linear_attention` pose problème (kernels `fla` absents), se
  replier sur les 6 couches `full_attention` (indices 3, 7, 11, 15, 19, 23).

---

*Prefix + LoRA — LoRA après Prefix-only Hierarchical sur Qwen3.8-27B-NVFP4*
