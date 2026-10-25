from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import Config
from .readers import Chunk, read_file
from .store import Store
from .walk import FileHit


@dataclass
class BuildStats:
    files: int = 0
    files_failed: int = 0
    chunks: int = 0
    tokens: int = 0
    seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)
    generated_at: str = ""

    def summary(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "files": self.files,
            "files_failed": self.files_failed,
            "chunks": self.chunks,
            "tokens": self.tokens,
            "seconds": round(self.seconds, 2),
            "chunks_per_second": round(self.chunks / self.seconds, 2) if self.seconds else 0.0,
            "errors": self.errors,
        }


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def embed_text(chunk: Chunk) -> str:
    return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text


def _chunk_rows(
    hit: FileHit,
    doc_id: str,
    content_hash: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
    model_id: str,
) -> list[dict]:
    rows: list[dict] = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        rows.append(
            {
                "node_id": f"{doc_id}#{index}",
                "doc_id": doc_id,
                "root": hit.root,
                "path": hit.path,
                "rel": hit.rel,
                "category": hit.category,
                "heading": chunk.heading,
                "symbol": chunk.symbol,
                "cell_index": chunk.cell_index,
                "cell_type": chunk.cell_type,
                "page": chunk.page,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "content_hash": content_hash,
                "model_id": model_id,
                "vector": [float(value) for value in vector],
            }
        )
    return rows


def build(config: Config, hits: list[FileHit], embedder, rebuild: bool = True) -> BuildStats:
    started = time.perf_counter()
    store = Store.open(config, embedder.dim, embedder.model_id, rebuild=rebuild)
    stats = BuildStats(generated_at=datetime.now(UTC).isoformat())
    indexed_at = stats.generated_at
    chunk_rows: list[dict] = []
    document_rows: list[dict] = []

    for hit in hits:
        path = Path(hit.path)
        try:
            content_hash = hash_file(path)
            mtime = path.stat().st_mtime
        except OSError as exc:
            stats.files_failed += 1
            stats.errors.append({"root": hit.root, "path": hit.rel, "error": f"stat: {exc}"})
            document_rows.append(
                {
                    "doc_id": f"{hit.root}|{hit.rel.casefold()}",
                    "root": hit.root,
                    "path": hit.path,
                    "rel": hit.rel,
                    "category": hit.category,
                    "size": hit.size,
                    "mtime": 0.0,
                    "content_hash": "",
                    "status": "error",
                    "chunks": 0,
                    "indexed_at": indexed_at,
                    "error": str(exc),
                }
            )
            continue

        doc_id = f"{hit.root}|{hit.rel.casefold()}"
        try:
            chunks = read_file(path, hit.category, config.chunking)
        except Exception as exc:  # noqa: BLE001 - record the failure and continue
            stats.files_failed += 1
            stats.errors.append({"root": hit.root, "path": hit.rel, "error": f"{type(exc).__name__}: {exc}"})
            document_rows.append(
                {
                    "doc_id": doc_id,
                    "root": hit.root,
                    "path": hit.path,
                    "rel": hit.rel,
                    "category": hit.category,
                    "size": hit.size,
                    "mtime": mtime,
                    "content_hash": content_hash,
                    "status": "error",
                    "chunks": 0,
                    "indexed_at": indexed_at,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        vectors = embedder.embed_documents([embed_text(chunk) for chunk in chunks])
        chunk_rows.extend(_chunk_rows(hit, doc_id, content_hash, chunks, vectors, embedder.model_id))
        document_rows.append(
            {
                "doc_id": doc_id,
                "root": hit.root,
                "path": hit.path,
                "rel": hit.rel,
                "category": hit.category,
                "size": hit.size,
                "mtime": mtime,
                "content_hash": content_hash,
                "status": "indexed",
                "chunks": len(chunks),
                "indexed_at": indexed_at,
                "error": None,
            }
        )
        stats.files += 1
        stats.chunks += len(chunks)
        stats.tokens += sum(chunk.token_count for chunk in chunks)

        if len(chunk_rows) >= 1000:
            store.add_chunks(chunk_rows)
            chunk_rows = []

    store.add_chunks(chunk_rows)
    store.add_documents(document_rows)
    store.finish()
    stats.seconds = time.perf_counter() - started
    return stats
