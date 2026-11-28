> **Nom historique :** Stage A. Journal de progression conservé pour l'historique.

# Suivi — Prefix-only Hierarchical encoder sur Qwen3.8-27B-NVFP4

> Fichier de progression tenu à jour au fil de l'exécution.
> Plan de référence : `STAGE_A_HIERARCHICAL_QWEN38_NVFP4_PLAN.md`.
> Estimations issues du plan ; « réel » = durée observée (horodatage UTC).

## Résumé d'état

| Champ | Valeur |
|---|---|
| Démarré le | 2026-11-27 01:30 UTC |
| Dernière mise à jour | 2026-11-27 20:46 UTC |
| Jalon courant | ✅ Prefix-only 8× terminé (pipeline + run 1 000 steps + éval) |
| Statut global | ✅ Terminé pour cette itération |

## Tableau de progression

| # | Étape | Estimé | Début (UTC) | Fin (UTC) | Réel | Statut | Notes |
|---|---|---|---:|---:|---:|---|---|
| P0 | Audit environnement + rédaction plan | 30 min | 2026-11-27 01:25 | 2026-11-27 01:30 | ~5 min | ✅ | Venv, poids, archi, quant vérifiés |
| M0.1 | Installer `compressed-tensors` | 10 min | 2026-11-27 01:33 | 2026-11-27 01:36 | ~3 min | ✅ | v0.20.1 installé |
| M0.2 | Écrire `experiments/03_qwen38_hierarchical/prefix_only/spike_load.py` | 30 min | 2026-11-27 01:31 | 2026-11-27 01:36 | ~5 min | ✅ | Script + requirements + install.sh |
| M0.3 | Charger le backbone gelé (27B NVFP4) | 30–60 min | 2026-11-27 04:45 | 2026-11-27 04:48 | ~3 min | ✅ | 1er essai 01:37 KO (FP8 sans kernels) ; 2e essai déquantifié OK, 52,7 Gio |
| M0.4 | Forward `inputs_embeds` + mesures (temps, VRAM) | 15 min | 2026-11-27 04:48 | 2026-11-27 04:49 | ~1 min | ✅ | seq 32 : 1,87 s ; pic 52,77 Gio |
| M0.5 | Backward via préfixe factice | 15 min | 2026-11-27 04:49 | 2026-11-27 05:18 | ~29 min | ✅ | Correctif wrappers quant ; backward 1,02 s, pic 55,6 Gio |
| M1 | `hierarchical.py` + test unitaire shapes/gradient | 1 h | 2026-11-27 04:45 | 2026-11-27 04:46 | ~2 min | ✅ | Port `ResidualConvBlock` + `Projector` + séparateur ; tests OK |
| M2 | `wrapper.py` + `data.py` + `train_lm.py` + `eval.py` | 1 h | 2026-11-27 04:46 | 2026-11-27 04:49 | ~3 min | ✅ | Code écrit ; tests `test_hierarchical.py` + `test_wrapper.py` OK |
| M2b | Overfit 1 batch (pipeline complet) | 30 min | 2026-11-27 04:59 | 2026-11-27 05:03 | ~4 min | ✅ | Loss 4,06→3,52 en 20 steps ; 0,54 step/s ; 136 M params |
| M3 | `train_recon.py` warm-up (petit corpus) | 2–4 h | — | — | — | ⬜ | Non nécessaire : A1 fonctionne |
| M4 | `eval.py` 4×/8×/16× vs baselines | 1–3 h | 2026-11-27 05:16 | 2026-11-27 05:20 | ~4 min | ✅ | Éval step 100 : comp 8,19 |
| M4b | Éval finale 50 batches (step 1 000) | 30 min | 2026-11-27 20:38 | 2026-11-27 20:45 | ~7 min | ✅ | comp **7,82** / trunc 4,85 / meanpool 9,31 / full 3,89 |
| M5 | Run court continuation CE 8× | 4–12 h | 2026-11-27 05:03 | 2026-11-27 05:15 | ~12 min | ✅ | PPL val 12,72 → **11,76** (100 steps) ; 178 M params ; 5,3 s/step |
| M5b | Run long 8× (1 000 steps) | 2–4 h | 2026-11-27 05:22 | 2026-11-27 08:17 | ~2 h 55 | ✅ | Val 8 batches : 8,09 → **7,71** (best 7,69) ; plateau dès step 500 |

Légende : ✅ terminé · 🟡 en cours · ⬜ à faire · ❌ bloqué/échec.

## Résultats à date

### Run court 8× (3 blocs, bottleneck 1024, contexte 1024 → 129 tokens)
- 100 steps, 200 échantillons vus, ~9 min d'entraînement.
- Validation (4 batches) : PPL **12,72** (step 25) → **12,25** (50) → **11,90** (75) → **11,76** (100).
- 178 305 024 paramètres entraînables ; **0,19 step/s** (~5,3 s/update).

### Run long 8× (1 000 steps, checkpoint final)
- 1 000 steps, grad-accum 4, **0,10 step/s**, ~2 h 55.
- Validation interne (8 batches) :

| Step | 100 | 200 | 300 | 500 | 700 | 900 | 1 000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPL | 8,09 | 7,94 | 7,78 | 7,75 | 7,74 | **7,69** | **7,71** |

- Plateau ~7,7 dès le step 500.
- **Éval finale 50 batches** : PPL **7,82** (NLL 2,0565), contre 8,19 au step 100.

### Évaluation comparative (50 batches, 6 400 tokens de continuation)

| Mode | Tokens | PPL (step 100) | PPL (step 1 000) | vs full |
|---|---:|---:|---:|---:|
| Contexte complet | 1 024 | 3,89 | **3,89** | — |
| Troncature (derniers tokens) | 129 | 4,85 | **4,85** | +0,96 |
| **Compresseur hiérarchique** | 129 | 8,19 | **7,82** | +3,93 |
| Mean-pool | 129 | 9,31 | **9,31** | +5,42 |

Lecture : le run long améliore le compresseur de **8,19 → 7,82** (−4,5 % de PPL
relative) et il bat le mean-pool de **16 %**. Il reste **+61 %** au-dessus de la
troncature (7,82 vs 4,85) et **2×** au-dessus du contexte complet. À 1 000 steps
et avec un bottleneck 1024, l'encodeur n'a donc pas encore appris à retenir
l'information récente aussi bien que les 129 derniers tokens bruts.

## Bilan estimé vs réel

| Phase | Estimé (plan) | Réel | Écart |
|---|---|---|---|
| Audit + plan | 30 min | ~5 min | −25 min |
| M0 chargement + forward | 30–60 min | ~3 min | très en avance |
| M0 backward + debug | 15 min | ~30 min (2 échecs + correctif) | +15 min |
| M1 encodeur + tests | 1 h | ~2 min | très en avance |
| M2 wrapper/data/train/eval + tests | 1 h | ~3 min | très en avance |
| M2b overfit 1 batch | 30 min | ~4 min | en avance |
| M3/M5 run court 8× (100 steps) | 4–12 h (run complet) | ~12 min (run court) | n/a (échelle réduite) |
| M4 évaluation 4 modes | 1–3 h | ~4 min | en avance |
| M5b run long 8× (1 000 steps) | 2–4 h | ~2 h 55 | dans l'estimation |
| M4b évaluation finale | 30 min | ~7 min | en avance |
| **Pipeline + run 8× complet** | **1–2 j** | **~4 h** (hors debug) | **très en avance** |

Le jalon « premier Prefix-only utilisable » est atteint et le premier run 8× complet
est terminé : chargement, gradient, encodeur, entraînement et évaluation
fonctionnent de bout en bout. Il reste à améliorer la qualité.

## Run long (M5b) — terminé

- Log : `experiments/03_qwen38_hierarchical/prefix_only/logs/m5b_run1.log`
- Checkpoints : `experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/` (steps 250/500/750/1000 + final)
- Éval finale : `experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_run1.json`

Pour réévaluer :

```bash
cd ~/Documents/optizip
learning/.venv-learning/bin/python experiments/03_qwen38_hierarchical/prefix_only/eval.py \
  --model ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7 \
  --data /shared/articles_part_b.jsonl --mode all \
  --n-blocks 3 --mid-channels 1024 \
  --checkpoint experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/compressor_final.pt \
  --context-tokens 1024 --continuation-tokens 128 \
  --max-batches 50 --take 50 \
  --output experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_run1.json
```

## Prochaines étapes

1. **Capacité** : passer du bottleneck 1024 aux 5120 canaux (ou 2048), pour se
   rapprocher de l'encodeur du papier.
2. **Durée / batch effectif** : 5 000–10 000 steps avec grad-accum 8–16 ; le
   plateau à 7,7 suggère que 1 000 steps ne suffisent pas.
3. **Hybride** : ajouter K tokens texte non compressés après le préfixe
   (comme le papier bad-autoencoding), ce qui devrait battre la troncature.
4. **Ratios** : répéter l'éval en 4× et 16× pour tracer PPL vs compression.
5. **Deux étapes** : warm-up reconstruction (autoencoding) puis CE de
   continuation, si le run direct plafonne.

## Journal détaillé

### 2026-11-27 01:30 UTC — P0 terminé
- Audit : GB10 (cc 12.1), venv `learning/.venv-learning` (torch 2.13.0+cu130,
  transformers 5.14.1, triton 3.7.1), poids 22 Go en cache local.
- `compressed_tensors`, `fla`, `causal_conv1d` absents → M0.1.
- Plan écrit dans `STAGE_A_HIERARCHICAL_QWEN38_NVFP4_PLAN.md`.

### 2026-11-27 01:33–01:36 UTC — M0.1 + M0.2 terminés
- `compressed-tensors` 0.20.1 installé dans le venv.
- `experiments/03_qwen38_hierarchical/prefix_only/spike_load.py`, `requirements.txt`, `install.sh` écrits.

### 2026-11-27 01:37 UTC — Premier essai M0 : chargement OK, forward KO
- Le checkpoint se charge (`run_compressed=True` par défaut) mais le forward
  échoue : `expected mat1 and mat2 to have the same dtype, BFloat16 != Float8_e4m3fn`.
- Cause : les couches FP8/NVFP4 exigent les kernels vLLM ; `compressed-tensors`
  seul ne fait que du QDQ.
- Décision : charger en **déquantifié** (`CompressedTensorsConfig(run_compressed=False)`),
  adapté à un backbone gelé. Coût mémoire ~54 Go BF16 (OK sur 121 Go unifiés).

### 2026-11-27 01:37 UTC — Process tué par un redémarrage serveur
- La décompression était à 72 % quand le serveur a redémarré. Aucun résultat
  perdu (le script est idempotent), relancé en arrière-plan.

### 2026-11-27 04:48 UTC — M0.3/M0.4 ✅ (go)
- Chargement déquantifié OK : **166,2 s**, **52,70 Gio** alloués, pic forward 52,77 Gio.
- Modèle : 28,29 Md params (langage + vision), dtype BF16 après décompression.
- Après gel : **0 paramètre entraînable** dans le backbone.
- Forward `inputs_embeds` seq 32 : **1,87 s**, logits `(1, 32, 248320)`.
- Interprétation : le chemin A1 (CE de continuation avec gradient à travers le
  backbone) est faisable en mémoire. Reste à mesurer le backward (M0.5) et le
  coût à longueur réaliste (2048) avec gradient checkpointing.
- Optimisation ajoutée : `lm_head` (248320×5120) n'est appliqué qu'aux
  positions utiles (Lp-1 .. fin), soit Lt+1 positions au lieu de Lp+Lt.

### 2026-11-27 04:45–04:58 UTC — M1 terminé, M2 écrit
- `experiments/03_qwen38_hierarchical/prefix_only/hierarchical.py` : `ResidualConvBlock` longueur-flexible,
  `BottleneckResidualConvBlock`, `HierarchicalEncoder`, `Projector`,
  `HierarchicalCompressor`. Test unitaire : longueurs 2048→512/256/128,
  cas impair 1001→126, backward OK, projecteur init identité.
- `experiments/03_qwen38_hierarchical/prefix_only/wrapper.py` : `load_backbone` (déquantifié) + `QwenHierarchicalLM`
  (backbone gelé, CE de continuation, `loss_from_prefix` pour les baselines).
- `experiments/03_qwen38_hierarchical/prefix_only/data.py` : streaming JSONL (`text`/`content`/`context_text`) →
  fenêtres contexte/continuation.
- `experiments/03_qwen38_hierarchical/prefix_only/train_lm.py`, `experiments/03_qwen38_hierarchical/prefix_only/eval.py`, `experiments/03_qwen38_hierarchical/prefix_only/config.py`.
- Note coût : à 5120 canaux, un bloc ≈ 210 M params (conv1 131 M + conv2 79 M),
  soit ≈ 630 M pour 3 blocs + 52 M de projecteur ≈ **682 M entraînables**
  (~1,4 Go BF16). `--mid-channels` permet un bottleneck si besoin.
- Tests unitaires : `test_hierarchical.py` (longueurs, gradient, projecteur
  identité, bottleneck) et `test_wrapper.py` (backbone factice, loss, baselines)
  passent.
- `experiments/03_qwen38_hierarchical/prefix_only/README.md` ajouté (commandes et notes).

### 2026-11-27 05:15 UTC — M0.5 : backward KO puis cause identifiée
- Premier backward : `loss.requires_grad=False`.
- Diagnostic instrumenté : `full.requires_grad=True` → `hidden.requires_grad=True`
  → **`logits.requires_grad=False`**. La coupure est dans `lm_head`, pas dans le
  backbone.
- Cause : compressed-tensors a remplacé le `forward` des `nn.Linear` par
  `quantized_forward`, qui détache la sortie. Dans le backbone, le gradient ne
  survivait que par les connexions résiduelles ; `lm_head` (sans résidu) coupait
  tout.
- Correctif : `strip_quant_wrappers()` rétablit `nn.Linear.forward` sur toutes
  les couches déquantifiées (poids BF16 déjà matérialisés). Appliqué dans
  `load_backbone` et dans le spike.
- Relance du backward avec ce correctif.

### 2026-11-27 05:18 UTC — M0.5 ✅ (gradient validé)
- `strip_quant_wrappers` retire **401** wrappers quantifiés.
- Backward : `hidden.requires_grad=True`, `logits.requires_grad=True`,
  `loss.requires_grad=True` ; **1,02 s**, loss 6,156, norme du grad 1,96,
  pic VRAM **55,56 Gio** (seq 64, sans gradient checkpointing).
- Conclusion : le chemin A1 est pleinement fonctionnel. Passage à M2b
  (overfit d'un batch avec le vrai backbone).

### 2026-11-27 05:03 UTC — M2b ✅ (pipeline complet)
- Config : 2 blocs, bottleneck 1024, contexte 256, continuation 64, 20 steps.
- 136 349 696 paramètres entraînables ; longueur compressée 65 (4×).
- Loss d'overfit : 4,06 (step 10) → **3,52** (step 20), PPL 33,6.
- Débit : **0,54 step/s** (~1,9 s/step) avec gradient checkpointing.
- Checkpoint : `experiments/03_qwen38_hierarchical/prefix_only/outputs/overfit/compressor_final.pt`.

### 2026-11-27 05:05 UTC — M3 lancé (run court 8×)
- 3 blocs (8×), bottleneck 1024, contexte 1024, continuation 128,
  grad-accum 2, 100 steps, gradient checkpointing.
- Validation sur `/shared/articles_part_b.jsonl` (fichier distinct).
- Sortie : `experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_short/`.

### 2026-11-27 05:15 UTC — M3/M5 ✅ (run court 8×)
- 178 305 024 paramètres entraînables ; longueur compressée 129 (8×).
- Backbone chargé en 175,5 s ; 100 steps en ~9 min ; **0,19 step/s**
  (~5,3 s par update, ~2,6 s par micro-batch).
- Loss d'entraînement bruitée (batch 1) mais décroissante en tendance ;
  validation : PPL 12,72 (step 25) → 12,25 (50) → 11,90 (75) → **11,76** (100).
- Checkpoints : `compressor_step_000050.pt`, `compressor_step_000100.pt`,
  `compressor_final.pt`.

### 2026-11-27 05:16 UTC — M4 lancé (évaluation comparative)
- Modes : compressor / truncation / meanpool / full, 50 batches sur part_b,
  même budget de 129 tokens de préfixe (hors `full`).
- Sortie : `experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_all.json`.

### 2026-11-27 05:20 UTC — M4 ✅ (résultats)
- full **3,89** | truncation **4,85** | compressor **8,19** | meanpool **9,31**.
- 6 400 tokens de continuation, 187 s (un seul chargement du modèle).
- Le compresseur bat le mean-pool mais pas la troncature après 100 steps.

### 2026-11-27 08:17 UTC — M5b ✅ (run long 8× terminé)
- 1 000 steps, grad-accum 4, **0,10 step/s**, durée **~2 h 55**.
- Validation 8 batches : 8,09 (100) → 7,94 (200) → 7,78 (300) → 7,75 (500)
  → 7,72 (600) → **7,69** (900, meilleure) → **7,71** (1 000).
- Plateau à ~7,7 atteint dès le step 500 ; le cosine schedule n'apporte plus
  grand-chose ensuite.
- Checkpoints : steps 250/500/750/1000 + `compressor_final.pt` (341 Mo).

### 2026-11-27 20:45 UTC — M4b ✅ (éval finale)
- 50 batches, 6 400 tokens, même protocole que l'éval du step 100.
- **Compresseur : 7,82** (NLL 2,0565), contre 8,19 au step 100.
- Troncature 4,85 · mean-pool 9,31 · contexte complet 3,89.
- Le compresseur bat le mean-pool de 16 % mais reste 61 % au-dessus de la
  troncature. Résultat cohérent avec le plateau de validation (~7,7).
- Sortie : `experiments/03_qwen38_hierarchical/prefix_only/outputs/eval_run1.json`, log `experiments/03_qwen38_hierarchical/prefix_only/logs/m4_eval_run1.log`.

## Incidents / décisions

- **FP8/NVFP4 hors vLLM** : le forward échoue en mode compressé (pas de kernels).
  Décision : charger déquantifié (`run_compressed=False`, BF16, ~53 Gio).
- **Gradient coupé par compressed-tensors** : `quantized_forward` détache les
  sorties ; `strip_quant_wrappers()` rétablit `nn.Linear.forward` sur 401
  couches. Sans ce correctif, `loss.backward()` échoue.
- **Redémarrage serveur** pendant la décompression : run relancé, aucun résultat
  perdu (scripts idempotents).
- **Backbone en mode train** : nécessaire pour activer le gradient checkpointing
  (`GradientCheckpointingLayer` teste `self.training`) ; sans dropout actif.
- **Coût encodeur** : à 5120 canaux, ~210 M params/bloc ; le bottleneck 1024
  (~178 M pour 3 blocs) est utilisé pour les premiers runs.
