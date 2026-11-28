# Capacity + reconstruction (ex-Stage C)

**Statut : supporté par le runner.** Deux phases dans un seul `RunConfig` :

1. `recon` — reconstruction CE du contexte à partir du préfixe compressé.
2. `lm` — CE de continuation, comme `prefix_only`.

## Config

- Preset : `optizip.presets.capacity_recon()`
- JSON : [`../../experiments/03_qwen38_hierarchical/configs/capacity_recon.json`](../../experiments/03_qwen38_hierarchical/configs/capacity_recon.json)

Valeurs par défaut : encodeur bottleneck **2048**, 3 blocs (8×), warm-up
reconstruction 1 000 steps, puis continuation 2 000 steps.

## Commande

```bash
learning/.venv-learning/bin/python -m optizip.run --preset capacity_recon
# ou
learning/.venv-learning/bin/python -m optizip.run --config experiments/03_qwen38_hierarchical/configs/capacity_recon.json
```

## Notes de lignée

- Un encodeur 2048 ne peut pas charger les poids d'un encodeur 1024 :
  `strict_spec=True` refuse le mélange. Démarrer à zéro, ou charger uniquement
  le projecteur (`init_components=("projector",)` — à exposer dans une
  prochaine itération).
- La phase `recon` utilise `loss_from_prefix(prefix, context_ids)` : le LM reste
  gelé, seul le préfixe reçoit du gradient.
- `reconstruction_target="embeddings"` (MSE sans le 27B) est réservé pour plus
  tard ; seul `"context"` est implémenté.

Voir [`capacity_recon.md`](capacity_recon.md) pour le protocole détaillé.
