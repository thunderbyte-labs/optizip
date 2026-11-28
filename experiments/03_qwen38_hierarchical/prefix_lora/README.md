# Prefix + LoRA (ex-Stage B)

**Statut : implémenté.** `AdapterSpec`, `apply_adapters` et
`LoRALinear` injectent des adapters dans le backbone gelé ; le bundle
sauvegarde `components["lora"]` et un fichier `lora_adapters*.pt` séparé.

## Intention

- Repartir d'un checkpoint `prefix_only` (encodeur + projecteur + séparateur).
- Ajouter un LoRA sur les 6 premières couches du décodeur Qwen.
- Continuer en CE de continuation, sans mode hybride.
- LR plus bas pour le préfixe (1e-5) et 1e-4 pour LoRA.

## Ciblage hybride

Qwen3.8 alterne `linear_attention` et `full_attention` :

- couches 0,1,2,4,5 → `in_proj_qkv`, `in_proj_z`, `out_proj` ;
- couche 3 → `q_proj`, `k_proj`, `v_proj`, `o_proj`.

Soit 19 modules pour les 6 premières couches.

## Config

- Preset : `optizip.presets.prefix_lora()`
- JSON : [`../../configs/prefix_lora.json`](../../configs/prefix_lora.json)

`init_from` doit pointer vers un `checkpoint.pt` de `prefix_only` de même
spec (`mid_channels=5120`, 3 blocs, kernel 5).

## Commande

```bash
learning/.venv-learning/bin/python -m optizip.run \
  --config experiments/03_qwen38_hierarchical/configs/prefix_lora.json
```

## Tests

`tests/test_lora.py` couvre :

- `B=0` ⇒ sorties bit-identiques au modèle de base ;
- seuls préfixe + LoRA ont `requires_grad=True` ;
- ciblage hybride (19 modules) ;
- sauvegarde/rechargement du composant `lora` et des fichiers séparés ;
- éval avec et sans LoRA ;
- rejet d'un spec LoRA incompatible.

Voir [`docs/experiments/qwen38_hierarchical/prefix_lora.md`](../../../../docs/experiments/qwen38_hierarchical/prefix_lora.md)
pour le protocole détaillé.
