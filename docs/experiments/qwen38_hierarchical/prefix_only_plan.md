> **Nom historique :** Stage A. Plan d'exécution conservé pour l'historique.

# Plan d'exécution — Prefix-only : Hierarchical encoder sur Qwen3.8-27B-NVFP4

> Document de travail pour l'agent Build. Le suivi (estimé vs réel) est tenu dans
> `STAGE_A_HIERARCHICAL_QWEN38_NVFP4_Progress.md`.
>
> Source : `STAGE_A_HIERARCHICAL_QWEN38_NVFP4.md`.

## 0. Objectif

Insérer un **encodeur hiérarchique** (blocs conv résiduels qui divisent la longueur
de séquence par 2 à chaque bloc) **après `embed_tokens`** et **avant `layers[0]`**
de `unsloth/Qwen3.8-27B-NVFP4`, plus un **projecteur** 5120 → 5120.

- Qwen3.8-27B reste **entièrement gelé** (poids NVFP4/FP8, jamais mis à jour).
- Entraînables : encodeur hiérarchique + projecteur + séparateur optionnel.
- But : continuation CE sur contexte compressé, à budget de tokens ≪ tokens BPE.

## 1. Faits vérifiés (environnement réel)

| Élément | Valeur constatée |
|---|---|
| GPU | NVIDIA GB10, compute capability 12.1, CUDA 13 |
| Venv cible | `~/Documents/optizip/learning/.venv-learning` |
| Versions | torch 2.13.0+cu130, transformers 5.14.1, triton 3.7.1, accelerate 1.14.0 |
| Poids locaux | `~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7` (22 Go) |
| Architecture | `Qwen3_5ForConditionalGeneration` (multimodal), `model_type=qwen3_5` |
| Dimension | `hidden_size=5120`, `vocab=248320`, `64 layers`, `bos/eos=248044`, `lm_head` non lié |
| Attention | hybride : 1 couche / 4 = full attention, sinon **GatedDeltaNet** (linear attention) |
| Fallback | transformers 5.14.1 fournit `torch_chunk_gated_delta_rule` → forward correct sans FLA (plus lent) |
| Quantization | `compressed-tensors`, mixte **NVFP4** (MLP) + **FP8** (attn, lm_head, dernières couches) |
| Clés de poids | `lm_head.*`, `model.language_model.*`, `model.visual.*` (ignoré), `mtp.*` (ignoré) |
| Manquant | `compressed-tensors` (obligatoire), `flash-linear-attention` + `causal-conv1d` (optionnels) |

## 2. Actifs réutilisables

1. `experiments/02_bad_autoencoding/trainers/conv1d_residual.py` → `ResidualConvBlock`
   (Conv1d k5 s1 → GroupNorm(1) → GELU → Conv1d k3 s2 → GroupNorm ; skip
   `adaptive_avg_pool1d` ; GELU final). À porter en **version longueur flexible**.
2. `optizip/learning/train_optical_adapter_phase1.py` → pattern d'injection
   `inputs_embeds` + labels `-100` sur préfixe, backbone Qwen gelé.
3. `optizip/models/optical_adapter.py` → pattern projecteur
   `RMSNorm → Linear → SiLU → Linear`.

## 3. Décisions techniques verrouillées

- **Venv** : réutiliser `learning/.venv-learning` ; ajouter `compressed-tensors`.
- **Chargeur** : charger `Qwen3_5ForConditionalGeneration` en **déquantifié**
  (`CompressedTensorsConfig(run_compressed=False)`), puis retirer les wrappers
  `quantized_forward` de compressed-tensors (`strip_quant_wrappers`) : sinon la
  sortie de `lm_head` est détachée et `loss.requires_grad == False`. N'utiliser
  que `model.language_model` + `lm_head`. Ne jamais appeler `model.visual`.
- **Attention** : fallback torch natif. N'installer FLA que si le débit bloque.
- **Gel** : `requires_grad=False` sur tout le backbone, **pas** de `torch.no_grad()`
  (il faut `∂loss/∂inputs_embeds`). Le préfixe compressé est le seul nœud
  `requires_grad`.
- **Encodage** : mode **ratio** (`n_blocks` : 2 = 4×, 3 = 8×, 4 = 16×), entrée de
  longueur variable, padding pair avant chaque downsample, sortie
  `ceil(L / 2^n_blocks)`.
- **Projecteur** : `RMSNorm → Linear → SiLU → Linear`, 2ᵉ `Linear` init ≈ 0
  (démarrage ≈ identité).
- **Loss** : warm-up **reconstruction d'embeddings** (cheap, sans le 27B), puis
  **CE de continuation** contre le LM gelé (recette recon → LM du papier).
- **Checkpoints** : encodeur + projecteur + séparateur uniquement.

## 4. Arborescence

```
~/Documents/optizip/experiments/03_qwen38_hierarchical/prefix_only/
├── spike_load.py          # M0 : charge + forward + mesures
├── hierarchical.py        # ResidualConvBlock (port) + HierarchicalEncoder + Projector
├── wrapper.py             # QwenHierarchicalLM : gel + forward + generate
├── data.py                # dataset streaming texte -> contexte/continuation
├── train_recon.py         # warm-up autoencoding (sans 27B)
├── train_lm.py            # continuation CE contre LM gelé
├── eval.py                # PPL + baselines 4×/8×/16×
├── config.py              # argparse partagé
├── requirements.txt
└── install.sh
```

## 5. Jalons et critères de sortie

| Jalon | Livrable | Go/No-go |
|---|---|---|
| **M0** | `spike_load.py` : charge le backbone gelé, un forward `inputs_embeds`, imprime shapes, timing, VRAM | Backbone charge et forward sur GB10 |
| **M1** | `hierarchical.py` + test unitaire : L=2048 → 512/256/128, backward OK | shapes exacts, gradient OK |
| **M2** | `wrapper.py` forward complet (compress + inject + labels) + overfit 1 batch | loss décroît |
| **M3** | `train_recon.py` puis `train_lm.py` petit corpus | PPL < baseline truncation |
| **M4** | `eval.py` multi-ratio vs baselines | tableau comparatif |

## 6. Chemin critique et décision au spike (M0)

Risque n°1 : charger/faire tourner du NVFP4/FP8 **hors vLLM** sur sm_121a. M0 tranche.

- **Si M0 OK (A1 faisable)** : CE de continuation contre le LM gelé, gradient à
  travers le backbone, `gradient_checkpointing_enable()`, `use_cache=False`.
- **Si M0 lent/OOM (fallback A2)** : entraîner encodeur + projecteur + petit
  décodeur conv en **reconstruction d'embeddings** (aucun 27B dans la boucle),
  puis évaluer en injectant le préfixe compressé dans le LM gelé (inférence seule).

**Recommandation** : M0 d'abord, puis A2 en warm-up (rapide), puis A1 si la
VRAM/temps le permet.

## 7. Squelettes de code

### `experiments/03_qwen38_hierarchical/prefix_only/hierarchical.py`

```python
class ResidualConvBlock(nn.Module):           # porté de conv1d_residual.py
    def __init__(self, ch=5120, k1=5, k2=3):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, k1, 1, k1 // 2, bias=False)
        self.norm1 = nn.GroupNorm(1, ch)
        self.conv2 = nn.Conv1d(ch, ch, k2, 2, 1, bias=False)  # stride 2 => /2
        self.norm2 = nn.GroupNorm(1, ch)

    def forward(self, x):                     # x: [B, ch, L]
        if x.shape[-1] % 2:
            x = F.pad(x, (0, 1))
        out = self.norm2(self.conv2(F.gelu(self.norm1(self.conv1(x)))))
        out = out + F.adaptive_avg_pool1d(x, out.shape[-1])
        return F.gelu(out)


class HierarchicalEncoder(nn.Module):
    def __init__(self, hidden=5120, n_blocks=3):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualConvBlock(hidden) for _ in range(n_blocks)])

    def forward(self, embeds):                # [B, L, H]
        x = embeds.transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        return x.transpose(1, 2)              # [B, ceil(L/2^n), H]


class Projector(nn.Module):
    def __init__(self, d=5120):
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.l1 = nn.Linear(d, d, bias=False)
        self.l2 = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.l2.weight)

    def forward(self, x):
        return self.l2(F.silu(self.l1(self.norm(x))))
```

### `experiments/03_qwen38_hierarchical/prefix_only/wrapper.py` (cœur du forward)

```python
class QwenHierarchicalLM(nn.Module):
    def __init__(self, lm, n_blocks=3, use_sep=True):
        super().__init__()
        self.lm = lm
        self.embed = lm.model.language_model.embed_tokens
        self.lm_head = lm.lm_head
        hidden = lm.config.text_config.hidden_size
        self.encoder = HierarchicalEncoder(hidden, n_blocks)
        self.projector = Projector(hidden)
        self.sep = nn.Parameter(torch.zeros(hidden)) if use_sep else None
        for p in lm.parameters():
            p.requires_grad = False

    def forward(self, ctx_ids, cont_ids):
        e = self.embed(ctx_ids)                       # [B, Lc, H] (no grad)
        c = self.projector(self.encoder(e))           # [B, Lp, H] (grad)
        if self.sep is not None:
            c = torch.cat([c, self.sep.expand(c.shape[0], 1, -1)], 1)
        te = self.embed(cont_ids)                     # [B, Lt, H] (no grad)
        embeds = torch.cat([c, te], 1)
        labels = torch.cat([
            torch.full((c.shape[0], c.shape[1]), -100, device=c.device, dtype=torch.long),
            cont_ids.to(c.device),
        ], 1)
        amask = torch.ones(embeds.shape[:2], device=c.device, dtype=torch.long)
        return self.lm(inputs_embeds=embeds, attention_mask=amask,
                       labels=labels, use_cache=False).loss
```

## 8. Commandes

```bash
cd ~/Documents/optizip
learning/.venv-learning/bin/pip install compressed-tensors

learning/.venv-learning/bin/python experiments/03_qwen38_hierarchical/prefix_only/spike_load.py \
  --model ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7

learning/.venv-learning/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_recon.py --n_blocks 3 --data /shared/articles_part_a.jsonl
learning/.venv-learning/bin/python experiments/03_qwen38_hierarchical/prefix_only/train_lm.py --n_blocks 3 --data <finewiki.jsonl>
```

## 9. Critères d'acceptation globaux

1. Backbone Qwen3.8 chargé gelé, un forward `inputs_embeds` OK sur GB10 (M0).
2. `L` tokens → `ceil(L / 2^n)` tokens ; backward traverse encodeur + projecteur seuls.
3. Checkpoints légers : encodeur + projecteur + séparateur. À 5120 canaux, un
   bloc ≈ 210 M params (conv1 131 M + conv2 79 M), soit ≈ 630 M pour 3 blocs
   + 52 M de projecteur ≈ **682 M entraînables** (~1,4 Go BF16). `--mid-channels`
   permet un encodeur bottleneck si le coût est trop élevé.
4. Tableau PPL vs (truncation, mean-pool, full) à 4×/8×/16×.
5. Assertion : `n_trainable_backbone == 0`.

## 10. Risques et mitigations

| Risque | Mitigation |
|---|---|
| NVFP4/FP8 non chargeable hors vLLM | M0 tranche ; sinon fallback A2 (reconstruction sans 27B) |
| Fallback torch GatedDeltaNet trop lent | Installer FLA/causal-conv1d si wheel dispo, sinon réduire L |
| OOM gradient à travers 64 couches | gradient checkpointing, batch 1, grad-accum |
| Tour vision inutile | Ne jamais appeler `model.visual` ; charger seulement `language_model` + `lm_head` si possible |

## 11. Estimation

| Phase | Estimation |
|---|---|
| Implémentation + debug forward (M0) | 0,5 j |
| Prefix-only warm-up + debug (M1–M2) | 0,5 j |
| Run recon + LM (M3–M4) | 4–12 h |
| **Total premier Prefix-only utilisable** | **1–2 j** |

Le suivi réel est dans `STAGE_A_HIERARCHICAL_QWEN38_NVFP4_Progress.md`.
