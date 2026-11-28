# Prefix + LoRA (ex-Stage B)

**Statut : préparé, non implémenté.** Le seam existe (`AdapterSpec`,
`apply_adapters`), le preset et la config sont prêts, mais `run(prefix_lora())`
lève volontairement `NotImplementedError`.

## Intention

- Repartir d'un checkpoint `prefix_only` (encodeur + projecteur + séparateur).
- Ajouter un LoRA sur les 4–8 premiers layers du décodeur Qwen.
- Continuer en CE de continuation, sans mode hybride.
- LR plus bas pour le préfixe (2e-5) et 1e-4 pour LoRA.

## Config

- Preset : `optizip.presets.prefix_lora()`
- JSON : [`../../experiments/03_qwen38_hierarchical/configs/prefix_lora.json`](../../experiments/03_qwen38_hierarchical/configs/prefix_lora.json)

Le champ `init_from` doit pointer vers un `checkpoint.pt` de `prefix_only`.

## Seam à implémenter

```python
from optizip.models.adapters import AdapterSpec, apply_adapters

spec = AdapterSpec(enabled=True, rank=16, layers=6)
apply_adapters(backbone, spec)   # TODO : LoRA
```

Test attendu avant tout entraînement : **LoRA avec `B=0` doit produire des
sorties bit-identiques au modèle de base** (équivalence d'initialisation).

## Commande future

```bash
learning/.venv-learning/bin/python -m optizip.run --preset prefix_lora \
  --set 'init_from="experiments/03_qwen38_hierarchical/prefix_only/outputs/lm_8x_run1/checkpoint.pt"'
```

Voir [`prefix_lora.md`](prefix_lora.md) pour le protocole détaillé.
