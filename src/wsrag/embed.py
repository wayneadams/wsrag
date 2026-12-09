from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

# One ONNX session stops scaling at about eight threads on a many-core CPU, so document
# embedding can fan out to worker processes that each hold their own session.
_worker_model: TextEmbedding | None = None


def _worker_init(model_name: str, cache_dir: str, threads: int) -> None:
    global _worker_model
    _worker_model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads)


def _worker_embed(texts: list[str]) -> list[np.ndarray]:
    return list(_worker_model.passage_embed(texts, batch_size=len(texts)))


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
    workers: int = 1
    worker_threads: int = 8
    _model: TextEmbedding = field(init=False, repr=False)
    _pool: ProcessPoolExecutor | None = field(init=False, repr=False, default=None)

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

    def _workers(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                self.workers,
                initializer=_worker_init,
                initargs=(self.model_name, str(self.cache_dir), self.worker_threads),
            )
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        # Batches are padded to their longest text, so embed in length order and restore the order after.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        ordered = [texts[index] for index in order]
        if self.workers > 1 and len(texts) > self.batch:
            size = max(1, min(self.batch, len(ordered) // (self.workers * 8)))
            batches = [ordered[start:start + size] for start in range(0, len(ordered), size)]
            vectors = [vector for part in self._workers().map(_worker_embed, batches) for vector in part]
        else:
            vectors = list(self._model.passage_embed(ordered, batch_size=self.batch))
        out: list[np.ndarray] = [None] * len(texts)
        for position, index in enumerate(order):
            out[index] = self._check(_normalise(vectors[position]))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        method = getattr(self._model, "query_embed", None) or self._model.embed
        vector = next(iter(method([text], batch_size=1)))
        return self._check(_normalise(vector))
