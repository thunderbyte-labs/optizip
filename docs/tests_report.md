# Rapport de tests — refactor monorepo & expériences

**Date :** 2026-11-28  
**Branche :** `refactor/unify-experiments`  
**Périmètre :** noyau `src/optizip`, runner unifié `run_experiment`, réorganisation
des expériences, reproduction `bad-autoencoding`.

---

## 1. Synthèse

| Catégorie | Résultat |
|---|---|
| Tests rapides CPU (root) | **29 passés**, 1 désélectionné (`gpu`) |
| Tests exp. 2 (`bad-autoencoding`) | **16 passés** |
| Test GPU réel (Qwen 27B) | **1 passé** en 5 min 34 |
| Vérification de non-régression 27B | **PPL identiques au bit près** |
| Golden de comportement | `tests/golden/prefix_only_fast.json` (21 Ko) |
| Backfill run 1024 | `metrics.jsonl` reconstruit : 110 enregistrements |

Total automatisé : **46 tests** (29 CPU + 16 exp. 2 + 1 GPU).

Commandes :

```bash
make test-fast     # 29 tests CPU
make test-exp2     # 16 tests exp. 2
make verify        # les deux
make test-gpu      # test 27B (~5 min 30)
```

---

## 2. Tests effectués

### 2.1 Tests rapides CPU (29)

| Fichier | Nb | Ce qui est vérifié |
|---|---:|---|
| `tests/test_golden_prefix_only.py` | 1 | Le comportement actuel est identique au golden d'avant refactor |
| `tests/test_prefix_only_targeted.py` | 5 | Longueurs encodeur, projecteur identité, masque `-100` + gel du backbone, datasets, collate |
| `tests/test_eval_harness.py` | 2 | Éval des 4 modes de préfixe, `per_sample_nll` |
| `tests/test_run_experiment.py` | 15 | Runner complet avec backbone factice : train/eval, checkpoints, legacy, reprise, 2 phases, historique, presets, configs |
| `tests/test_report.py` | 3 | Parsing `train.log`, comparaison multi-runs, backfill |
| `tests/test_exp2_reference.py` | 2 | Cibles natives conv1d et équivalence encodeur prefix-only ↔ exp. 2 |
| `tests/test_exp1_compiles.py` | 1 | Compilation de tous les fichiers de l'exp. 1 |

**Golden `prefix_only_fast.json`** fige, sur CPU et avec des seeds fixes :

- `ResidualConvBlock` et `BottleneckResidualConvBlock` : forward + gradients ;
- `HierarchicalEncoder` : 1 à 4 blocs, longueurs 2 / 17 / 64 / 1001 ;
- `Projector` : identité à l'init, cas MLP, gradients ;
- `HierarchicalPrefix` : longueur de sortie, ratio, nombre de paramètres ;
- wrapper Qwen avec backbone factice : loss, labels, gel, gradients, state dict ;
- préfixes `compressor` / `truncation` / `meanpool` / `full` ;
- datasets JSONL, `collate`, `TokenChunkDataset` ;
- valeurs par défaut d'argparse ;
- `OpticalAdapter` de l'exp. 1 (forward + gradients).

### 2.2 Tests exp. 2 (16)

| Fichier | Nb | Ce qui est vérifié |
|---|---:|---|
| `test_attn_fallback.py` | 4 | Sélection eager / flash-attention |
| `test_estimators.py` | 6 | Bootstrap, BCa, PPL corpus, projections |
| `test_gpu_doctor.py` | 4 | Parsing GPU, détection iGPU, verdicts |
| `test_per_sample_nll.py` | 2 | NLL par échantillon, sample entièrement masqué |

Ils passent après déplacement du dossier vers
`experiments/02_bad_autoencoding/` (via `.venv/bin/python -m pytest`).

### 2.3 Test GPU réel (1)

`tests/test_gpu_eval_regression.py` recharge le checkpoint historique
`prefix_only` et réévalue 50 batches avec le **nouveau runner**. Résultat :

| Mode | Référence (`eval_run1.json`) | Nouveau runner |
|---|---:|---:|
| Préfixe | 7,818434752533042 | **7,818434752533042** |
| Troncature | 4,850406423023331 | **4,850406423023331** |
| Mean-pool | 9,310043372700665 | **9,310043372700665** |
| Contexte complet | 3,8869584142003086 | **3,8869584142003086** |

Correspondance exacte, 6 400 tokens par mode. Détails :
`docs/experiments/qwen38_hierarchical/refactor_verification.md`.

### 2.4 Vérifications manuelles / end-to-end

- Test GPU réel : chargement du 27B, forward et éval 50 batches OK
  (couvre le chemin de chargement/forward ; `spike_load.py` n'a pas été
  relancé séparément après le refactor).
- `train_lm.py --help`, `eval.py --help` : entrypoints historiques OK.
- `test_hierarchical.py`, `test_wrapper.py` : tests historiques OK.
- `py_compile` de tous les fichiers de l'exp. 1 : OK.
- Backfill 1024 : 100 enregistrements train + 10 évals.
- Comparateur 1024 / 2048 / 5120 : OK, y compris colonnes de delta.
- Run `mid_channels=2048` : arrêté à 770, évals jusqu'à 700.
- Run `mid_channels=5120` : terminé 1 000 steps + éval finale 50 batches.

### 2.5 Résultats des runs (pour mémoire)

Évals intermédiaires 8 batches / 1 024 tokens :

| Step | 1024 | 2048 | 5120 |
|---:|---:|---:|---:|
| 100 | 8,090 | 7,954 | 7,916 |
| 200 | 7,940 | 7,839 | 7,801 |
| 300 | 7,780 | 7,732 | 7,770 |
| 400 | 7,890 | 7,672 | 7,627 |
| 500 | 7,750 | 7,672 | 7,650 |
| 600 | 7,720 | 7,680 | 7,635 |
| 700 | 7,740 | 7,646 | 7,657 |
| 800 | 7,710 | — | 7,620 |
| 900 | 7,690 | — | 7,612 |
| 1000 | 7,710 | — | **7,609** |

Éval finale 50 batches du 5120 : **7,791** contre **7,818** pour le 1024
(Δ −0,027), **mais avec un seed différent** (42 vs 0) : comparaison non
strictement appariée, à refaire.

---

## 3. Tests restants

### P0 — à faire avant de conclure sur les capacités

1. **Éval finale 5120 avec `seed=0`**  
   Le run 5120 a été évalué en 50 batches avec `seed=42`, alors que
   `eval_run1.json` (1024) a été produit avec `seed=0`. Les baselines diffèrent
   (troncature 4,637 vs 4,850), donc le Δ −0,027 n'est pas fiable. Relancer
   l'éval du checkpoint 5120 avec `seed=0`.

2. **Comparaison 2048 vs 5120 à protocole égal**  
   Le 2048 a été arrêté à 770 (dernière éval 700 : 7,646). Pour comparer
   proprement, soit terminer le 2048 jusqu'à 1 000, soit comparer uniquement
   les steps 100–700.

3. **Smoke test GPU du runner en entraînement**  
   Le test GPU actuel ne couvre que l'éval. Ajouter un test (ou un script)
   qui fait 2–3 steps réels avec le 27B, sauvegarde un checkpoint bundle et
   vérifie loss/gradients/step. Le runner est testé en CPU avec backbone
   factice, mais pas en entraînement réel.

### P1 — fonctionnalités préparées mais non validées

4. **Reprise réelle 2000 / 3000 steps**  
   Test unitaire existant sur backbone factice. Il reste à valider :
   - reprise « warm » depuis `checkpoint_step_000750.pt` (2048, sans optimiseur) ;
   - reprise avec `save_optimizer=True` (optimiseur restauré) ;
   - position du scheduler au step repris.

5. **`capacity_recon` en réel**  
   Testé avec backbone factice (2 phases recon → continuation). Pas encore
   lancé sur le 27B. À valider : phase reconstruction, sauvegarde entre phases,
   éval finale.

6. **Exp. 2 après déplacement**  
   Les 16 tests unitaires passent. Il manque un smoke run 1 step
   `conv1d_residual` sur GPU après le déplacement, et un `uv sync` de contrôle.

7. **LoRA (`prefix_lora`)**  
   Non implémenté. Tests à écrire lors de l'implémentation :
   - LoRA avec `B=0` ⇒ sorties bit-identiques au modèle de base ;
   - seuls préfixe + LoRA ont `requires_grad=True` ;
   - sauvegarde/rechargement du composant `lora` dans le bundle ;
   - éval avec et sans LoRA.

### P2 — qualité, outillage, industrialisation

8. **Statistiques**  
   `per_sample_nll` est testé, mais `bootstrap_samples` et
   `save_per_sample_nll` ne sont pas branchés (le runner lève
   `NotImplementedError`). Pas encore de test apparié compressor vs troncature.

9. **CLI du runner**  
   `--help`, `--config`, `--preset` fonctionnent. Ajouter des tests
   d'intégration CLI avec backbone factice : `--set`, `--dry-run`,
   `--output-dir`, `--run-name`.

10. **Outils de rapport**  
    Les fonctions de `optizip.report` sont testées. Les CLI
    `scripts/report_run.py` et `scripts/compare_ppl.py` ne le sont pas
    directement (vérifiés manuellement sur 3 colonnes).

11. **Exp. 1**  
    Compilation + `OpticalAdapter` golden uniquement. Pas de test
    entraînement phase 1/2 ni de test du microservice FastAPI.

12. **CI / environnements**  
    Pas de CI, pas de pre-commit. `envs/` n'est pas encore créé.
    Le symlink `artifacts/` vers `/shared` n'est pas créé.

13. **Performance / VRAM**  
    Pas de seuils de non-régression sur le temps par step ou la VRAM.
    Les débits sont mesurés manuellement (0,0968 / 0,0937 / 0,0926 step/s).

---

## 4. Limites connues

- **`save_optimizer=False`** sur les runs 2048 et 5120 : les checkpoints ne
  contiennent pas l'état AdamW. La reprise est « warm » (poids + step).
- **Seed d'éval finale** : 1024 historique en `seed=0`, runner actuel en
  `seed=42` ; les comparaisons finales 50 batches ne sont pas appariées.
- **Pas d'état de sampler** : une reprise redémarre le flux de données au début.
- **`reconstruction_target="embeddings"`** n'est pas implémenté ; seule la
  reconstruction de tokens (`context`) l'est.
- **Fonctions non branchées** : `bootstrap_samples`, `save_per_sample_nll`,
  `keep_last_n`, `compile`, `adafactor`, `use_wandb`.

---

## 5. Fichiers de référence

- `tests/golden/prefix_only_fast.json` — baseline de comportement.
- `docs/experiments/qwen38_hierarchical/refactor_verification.md` — preuve PPL exacte.
- `experiments/03_qwen38_hierarchical/prefix_only/outputs/` — runs et métriques.
- `/tmp/opencode/lm_8x_mid5120_report.txt` — rapport final du run 5120.
