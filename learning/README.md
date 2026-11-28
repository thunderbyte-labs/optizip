# Environnement legacy (`learning/.venv-learning`)

Ce dossier ne contient plus de code. Il conserve uniquement le venv historique
`learning/.venv-learning` pendant le refactor :

- torch 2.13.0+cu130, transformers 5.14.1, `compressed-tensors`, `pytest` ;
- utilisé par `make test-fast`, `make test-gpu` et les scripts historiques de
  `experiments/03_qwen38_hierarchical/prefix_only/`.

Les scripts de l'expérience 1 ont été déplacés vers
[`experiments/01_optical_adapter/`](../experiments/01_optical_adapter/).

À terme, les environnements seront recréés sous `envs/` (un par famille), et ce
dossier pourra être supprimé. Ne pas déplacer le venv tel quel : ses scripts
contiennent des chemins absolus.
