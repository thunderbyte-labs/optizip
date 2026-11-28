# Conventions

## Vocabulaire

| Terme | Sens |
|---|---|
| **backbone** | LM gelé (Qwen3.8-27B-NVFP4 en 03, DeepSeek-OCR en 02). |
| **prefix** | Ce qui est injecté avant `layers[0]` : encodeur + projecteur optionnel + séparateur optionnel. |
| **encoder** | Uniquement le downsampler conv (divise la longueur par `2**n_blocks`). |
| **projector** | Alignement de représentation (RMSNorm → Linear → SiLU → Linear), sans changer la longueur. |
| **separator** | Vecteur appris ajouté après le préfixe. |
| **compressor** | Ancien nom de `HierarchicalPrefix` ; conservé comme alias de compatibilité. |
| **variant** | Étiquette d'une configuration : `prefix_only`, `prefix_lora`, `capacity_recon`. Aucun `if variant` dans le code. |

## Nommage

- Famille : `qwen38_hierarchical`.
- Variantes : `prefix_only` (ex-A), `prefix_lora` (ex-B), `capacity_recon` (ex-C).
- Run : `<artifact_root>/<family>/<variant>/<run_name>/`.
- Les documents historiques gardent une ligne « Nom historique : Stage X ».
- Les anciens `args.json` et logs ne sont pas réécrits.

## Artefacts

- Nouveaux runs : `artifacts/` (symlink vers `/shared/optizip-shared/artifacts` à créer).
- Les 3 Go de `prefix_only/outputs/` sont conservés à leur nouvel emplacement.
- Les 102 Go d'exp. 2 restent dans `experiments/02_bad_autoencoding/outputs/`.
- Seuls les petits résultats (`eval.json`, `manifest.json`, rapports) sont versionnés.

## Checkpoints

Format `optizip.checkpoint` (version 1) :

```json
{
  "format_version": 1,
  "kind": "optizip.checkpoint",
  "spec": {"encoder": {...}, "projector": {...}, "use_separator": true},
  "components": {"prefix": {...}},
  "step": 1000,
  "phase": "lm",
  "lineage": {"init_from": "...", "resume_from": null}
}
```

Les anciens `compressor_final.pt` (`{"compressor": ..., "n_blocks": ..., "hidden": ...}`)
restent lisibles via `load_prefix_state`.

## Environnements

- Pendant le refactor : `learning/.venv-learning` reste en place, même s'il
  contient un ancien nom de dossier.
- À terme : un env par famille sous `envs/`.
- Ne **jamais** fusionner l'env de la famille 03 (transformers 5.x) avec
  exp. 2 (transformers 4.46) : les versions sont incompatibles.
- Un venv contient des chemins absolus : le déplacer casse les scripts
  console ; utiliser `.venv/bin/python -m ...` ou recréer avec `uv`.

## Tests

- Avant tout refactor : `learning/.venv-learning/bin/python tests/golden/capture.py`.
- À chaque changement : `make test-fast` (CPU exact) + `make test-exp2`.
- Aux jalons : smoke tests 27B avec tolérance (`rtol=1e-3`), car le GPU bf16
  n'est pas bit-exact.
- Ne régénérer `tests/golden/stage_a_fast.json` que pour un changement de
  comportement intentionnel, dans un commit dédié.
