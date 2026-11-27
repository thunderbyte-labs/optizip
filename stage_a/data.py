"""Datasets Stage A : texte brut -> (contexte, continuation) tokenisés.

Le corpus de départ est un JSONL avec un champ texte (`text`, `content` ou
`context_text`). On tokenise à la volée, on découpe une fenêtre
contexte + continuation, et on ignore les documents trop courts.
"""

from __future__ import annotations

import glob
import json
import random
from pathlib import Path
from typing import Iterable, Iterator

import torch
from torch.utils.data import Dataset, IterableDataset


def _extract_text(obj: dict) -> str | None:
    for key in ("text", "content", "context_text", "article"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


class JsonlTextDataset(IterableDataset):
    """Streaming JSONL, fenêtres contexte/continuation.

    Args:
        paths: fichier(s) JSONL ou glob.
        tokenizer: tokenizer Qwen3.8.
        context_tokens: longueur du contexte à compresser.
        continuation_tokens: longueur de la continuation supervisée.
        shuffle_buffer: taille du buffer de mélange (0 = ordre du fichier).
        seed: graine du mélange.
        take: nombre max de documents à lire (None = tous).
    """

    def __init__(
        self,
        paths: str | Iterable[str],
        tokenizer,
        context_tokens: int = 2048,
        continuation_tokens: int = 256,
        shuffle_buffer: int = 1000,
        seed: int = 42,
        take: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(paths, str):
            expanded = glob.glob(paths)
            self.paths = [Path(p) for p in (expanded or [paths])]
        else:
            self.paths = [Path(p) for p in paths]
        self.tokenizer = tokenizer
        self.context_tokens = context_tokens
        self.continuation_tokens = continuation_tokens
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.take = take

    def _lines(self) -> Iterator[str]:
        for path in self.paths:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    yield line

    def _samples(self) -> Iterator[dict]:
        rng = random.Random(self.seed)
        buffer: list[dict] = []
        n_docs = 0
        n_kept = 0

        for line in self._lines():
            if self.take is not None and n_docs >= self.take:
                break
            n_docs += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = _extract_text(obj)
            if not text:
                continue

            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            needed = self.context_tokens + self.continuation_tokens
            if len(ids) < needed:
                continue
            # Fenêtre aléatoire pour varier les exemples entre epochs.
            start = rng.randint(0, len(ids) - needed)
            window = ids[start : start + needed]
            sample = {
                "context_ids": torch.tensor(window[: self.context_tokens], dtype=torch.long),
                "continuation_ids": torch.tensor(
                    window[self.context_tokens :], dtype=torch.long
                ),
                "id": obj.get("id", f"doc{n_docs}"),
            }
            n_kept += 1

            if self.shuffle_buffer > 0:
                buffer.append(sample)
                if len(buffer) >= self.shuffle_buffer:
                    yield buffer.pop(rng.randrange(len(buffer)))
            else:
                yield sample

        rng.shuffle(buffer)
        yield from buffer

    def __iter__(self) -> Iterator[dict]:
        yield from self._samples()


class TokenChunkDataset(Dataset):
    """Dataset en mémoire pour overfit / tests : un seul texte découpé."""

    def __init__(self, text: str, tokenizer, context_tokens: int, continuation_tokens: int,
                 stride: int | None = None) -> None:
        self.tokenizer = tokenizer
        self.context_tokens = context_tokens
        self.continuation_tokens = continuation_tokens
        self.stride = stride or context_tokens
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        needed = context_tokens + continuation_tokens
        self.windows = [
            ids[i : i + needed]
            for i in range(0, max(1, len(ids) - needed + 1), self.stride)
            if len(ids[i : i + needed]) == needed
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        w = self.windows[idx]
        return {
            "context_ids": torch.tensor(w[: self.context_tokens], dtype=torch.long),
            "continuation_ids": torch.tensor(w[self.context_tokens :], dtype=torch.long),
            "id": str(idx),
        }


def collate(batch: list[dict], pad_token_id: int) -> dict:
    """Pads context et continuation à la longueur max du batch."""
    def pad(key: str) -> torch.Tensor:
        seqs = [b[key] for b in batch]
        max_len = max(s.shape[0] for s in seqs)
        out = torch.full((len(seqs), max_len), pad_token_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : s.shape[0]] = s
        return out

    return {
        "context_ids": pad("context_ids"),
        "continuation_ids": pad("continuation_ids"),
        "ids": [b["id"] for b in batch],
    }
