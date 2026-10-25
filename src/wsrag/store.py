from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import UTC, datetime

import lancedb
import pyarrow as pa

from .config import Config

SCHEMA_VERSION = 1


class StoreMismatch(RuntimeError):
    pass


def chunks_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("node_id", pa.string(), nullable=False),
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("root", pa.string(), nullable=False),
            pa.field("path", pa.string(), nullable=False),
            pa.field("rel", pa.string(), nullable=False),
            pa.field("category", pa.string(), nullable=False),
            pa.field("heading", pa.string()),
            pa.field("symbol", pa.string()),
            pa.field("cell_index", pa.int32()),
            pa.field("cell_type", pa.string()),
            pa.field("page", pa.int32()),
            pa.field("start_line", pa.int32()),
            pa.field("end_line", pa.int32()),
            pa.field("text", pa.string(), nullable=False),
            pa.field("token_count", pa.int32(), nullable=False),
            pa.field("content_hash", pa.string(), nullable=False),
            pa.field("model_id", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )


def documents_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("root", pa.string(), nullable=False),
            pa.field("path", pa.string(), nullable=False),
            pa.field("rel", pa.string(), nullable=False),
            pa.field("category", pa.string(), nullable=False),
            pa.field("size", pa.int64(), nullable=False),
            pa.field("mtime", pa.float64(), nullable=False),
            pa.field("content_hash", pa.string(), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("chunks", pa.int32(), nullable=False),
            pa.field("indexed_at", pa.string(), nullable=False),
            pa.field("error", pa.string()),
        ]
    )


def _meta_rows(config: Config, dim: int, model_id: str) -> list[dict[str, str]]:
    values = {
        "schema_version": str(SCHEMA_VERSION),
        "model_id": model_id,
        "dim": str(dim),
        "chunk_tokens": str(config.chunking.tokens),
        "overlap": str(config.chunking.overlap),
        "built_at": datetime.now(UTC).isoformat(),
    }
    return [{"key": key, "value": value} for key, value in values.items()]


def read_meta(db: lancedb.DBConnection) -> dict[str, str]:
    return {row["key"]: row["value"] for row in db.open_table("meta").to_arrow().to_pylist()}


@dataclass
class Store:
    db: lancedb.DBConnection
    chunks: lancedb.table.LanceTable
    documents: lancedb.table.LanceTable

    @classmethod
    def open(cls, config: Config, dim: int, model_id: str, rebuild: bool = False) -> Store:
        config.storage.index.mkdir(parents=True, exist_ok=True)
        db = lancedb.connect(str(config.storage.index))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            names = set(db.table_names())
        if rebuild:
            for name in ("chunks", "documents", "meta"):
                if name in names:
                    db.drop_table(name)
            names = set()

        if "chunks" in names:
            if "meta" not in names:
                raise StoreMismatch("index has chunks but no meta table; rebuild with --rebuild")
            existing = read_meta(db)
            if existing.get("model_id") != model_id or int(existing.get("dim", "0")) != dim:
                raise StoreMismatch(
                    f"index uses {existing.get('model_id')} at {existing.get('dim')} dimensions; "
                    f"configured {model_id} at {dim}. Rebuild with --rebuild."
                )
            chunks = db.open_table("chunks")
            documents = (
                db.open_table("documents")
                if "documents" in names
                else db.create_table("documents", schema=documents_schema())
            )
            return cls(db, chunks, documents)

        chunks = db.create_table("chunks", schema=chunks_schema(dim))
        documents = db.create_table("documents", schema=documents_schema())
        db.create_table("meta", data=_meta_rows(config, dim, model_id), mode="overwrite")
        return cls(db, chunks, documents)

    def add_chunks(self, rows: list[dict]) -> None:
        if rows:
            self.chunks.add(rows)

    def add_documents(self, rows: list[dict]) -> None:
        if rows:
            self.documents.add(rows)

    def finish(self) -> None:
        if self.chunks.count_rows() > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.chunks.create_fts_index("text", replace=True)

    def counts(self) -> dict[str, int]:
        return {
            "chunks": self.chunks.count_rows(),
            "documents": self.documents.count_rows(),
        }
