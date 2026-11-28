> **Nom historique :** Stage C. Variante `capacity_recon`.

# Capacity + reconstruction — Capacité encodeur + Warm-up reconstruction

## Objectif
Pousser la qualité du hierarchical encoder **sans mode hybride**, en combinant :
1. Une **capacité d’encodeur plus élevée**
2. Un **warm-up de reconstruction** (autoencoding) avant le CE de continuation

But : se rapprocher davantage de la troncature (actuellement 7.82 → cible 5.0–5.5).

## Contenu de la Capacity + reconstruction

### C1 — Encodeur plus large
- Passer le bottleneck de **1024 → 2048** (prioritaire)
- Optionnellement tester **5120** si la mémoire le permet
- Garder 3 blocs (8×) pour la comparabilité
- Relancer un entraînement CE (avec ou sans LoRA de Prefix + LoRA)

### C2 — Warm-up reconstruction
- **Étape 1** : entraîner uniquement l’encodeur + projector sur une loss de reconstruction (CE pour recoller le texte original à partir des tokens compressés)
- **Étape 2** : continuer en CE de continuation (comme Prefix-only / B)
- Durée warm-up : 500–2000 steps (ou jusqu’à PPL de reconstruction ~1.1–1.3)

## Ordre recommandé

1. **C2 d’abord** (warm-up reconstruction) sur l’encodeur actuel (bottleneck 1024)
   - Vérifier que la reconstruction devient bonne
   - Puis basculer en CE de continuation
2. **C1 ensuite** (encodeur 2048)
   - Nouveau warm-up reconstruction
   - Puis CE de continuation
   - Comparer à la version 1024
3. **Optionnel** : combiner avec le LoRA de Prefix + LoRA

## Attentes

| Configuration | PPL cible (8×) | Commentaire |
|---------------|----------------|-------------|
| Prefix-only actuel (1024) | 7.82 | Baseline |
| + Warm-up recon | 6.5–7.2 | Gain modéré |
| Encodeur 2048 + warm-up | 5.5–6.5 | Gain principal attendu |
| Encodeur 2048 + warm-up + LoRA | 5.0–5.8 | Meilleur scénario réaliste |

## Notes pratiques
- Le warm-up reconstruction est peu coûteux (même pipeline que Prefix-only).
- Un encodeur à 2048 canaux reste largement gérable sur DGX Spark.
- Garder les mêmes protocoles d’évaluation (vs truncation, mean-pool, full) pour mesurer le progrès réel.
- Sauvegarder les checkpoints d’encodeur à chaque étape (reconstruction puis CE).

## Ce qui n’est pas dans cette Capacity + reconstruction
- Mode hybride (explicitement exclu)
- Full finetune du 27B
- Changement radical d’architecture de l’encodeur

---

*Capacity + reconstruction — Capacité + Reconstruction warm-up sur Qwen3.8-27B-NVFP4*
