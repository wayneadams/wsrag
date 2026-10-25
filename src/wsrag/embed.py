from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding


def _normalise(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


@dataclass
class FastEmbedder:
    model_name: str
    dim: int
    cache_dir: Path
    batch: int = 32
    threads: int = 64
    _model: TextEmbedding = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.cache_dir),
            threads=self.threads,
        )

    @property
    def model_id(self) -> str:
        return self.model_name

    def _check(self, vector: np.ndarray) -> np.ndarray:
        if len(vector) != self.dim:
            raise ValueError(f"embedding dimension {len(vector)} does not match configured {self.dim}")
        return vector

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        method = getattr(self._model, "passage_embed", None) or self._model.embed
        vectors = list(method(texts, batch_size=self.batch))
        return [self._check(_normalise(vector)) for vector in vectors]

    def embed_query(self, text: str) -> np.ndarray:
        method = getattr(self._model, "query_embed", None) or self._model.embed
        vector = next(iter(method([text], batch_size=1)))
        return self._check(_normalise(vector))
