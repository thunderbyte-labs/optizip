# Experiments

| # | Expérience | Statut | Où |
|---|---|---|---|
| 01 | Optical adapter | ❌ non concluant, archivé | [`01_optical_adapter/`](01_optical_adapter/) |
| 02 | Bad autoencoding (reproduction) | ✅ référence figée | [`02_bad_autoencoding/`](02_bad_autoencoding/) · [`UPSTREAM.md`](02_bad_autoencoding/UPSTREAM.md) |
| 03 | Qwen3.8 hiérarchique | 🟡 actif | [`03_qwen38_hierarchical/`](03_qwen38_hierarchical/) |

Les expériences 01 et 02 gardent leur propre environnement et leur propre
cycle de vie. La famille 03 est pilotée par le runner unifié :

```python
from optizip.presets import prefix_only, prefix_lora, capacity_recon
from optizip.run import run

run(prefix_only())        # ex-Stage A
# run(prefix_lora())      # ex-Stage B — LoRA encore à implémenter
run(capacity_recon())     # ex-Stage C
```

Les documents historiques (plans, progress, résultats) sont dans
[`docs/experiments/`](../docs/experiments/).
