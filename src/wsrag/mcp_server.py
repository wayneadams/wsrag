from __future__ import annotations

import os
import threading
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .config import Config, load_config
from .embed import FastEmbedder
from .search import SearchEngine
from .store import read_meta

TEXT_CATEGORIES = {"markdown", "html", "notebooks", "source"}
MAX_LIMIT = 50
MAX_BYTES = 20000


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class Tools:
    def __init__(self, config: Config, embedder: FastEmbedder, engine: SearchEngine | None = None):
        self.config = config
        self.embedder = embedder
        self.engine = engine or SearchEngine(config, embedder)
        self.store = self.engine.store
        self._version_hint = config.storage.index / "chunks.lance" / "_versions" / "latest_version_hint.json"
        self._version_mtime = self._mtime()

    def _mtime(self) -> int:
        try:
            return self._version_hint.stat().st_mtime_ns
        except OSError:
            return 0

    def _refresh(self) -> None:
        mtime = self._mtime()
        if mtime and mtime != self._version_mtime:
            self.engine = SearchEngine(self.config, self.embedder)
            self.store = self.engine.store
            self._version_mtime = mtime

    def search(
        self,
        query: str,
        limit: int = 8,
        scope: str | None = None,
        kind: str | None = None,
        path_prefix: str | None = None,
        rerank: bool = True,
    ) -> dict:
        self._refresh()
        limit = max(1, min(int(limit), MAX_LIMIT))
        result = self.engine.search(
            query,
            limit=limit,
            scope=scope,
            kind=kind,
            path_prefix=path_prefix,
            rerank=rerank,
        )
        return result.as_dict()

    def list_documents(
        self,
        scope: str | None = None,
        kind: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        self._refresh()
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        rows = self.store.documents.to_arrow().to_pylist()
        if scope:
            rows = [row for row in rows if row["root"] == scope]
        if kind:
            rows = [row for row in rows if row["category"] == kind]
        rows.sort(key=lambda row: row["rel"].casefold())
        page = rows[offset:offset + limit]
        documents = [
            {
                "rel": row["rel"],
                "path": row["path"],
                "root": row["root"],
                "category": row["category"],
                "status": row["status"],
                "chunks": row["chunks"],
                "size": row["size"],
                "mtime": row["mtime"],
                "error": row["error"],
            }
            for row in page
        ]
        return {"documents": documents, "total": len(rows), "offset": offset, "limit": limit}

    def _document_row(self, scope: str | None, rel: str) -> dict | None:
        rows = self.store.documents.to_arrow().to_pylist()
        for row in rows:
            if row["rel"] == rel and (scope is None or row["root"] == scope):
                return row
        return None

    def get_document(self, path: str, max_bytes: int = 4000) -> dict:
        self._refresh()
        max_bytes = max(100, min(int(max_bytes), MAX_BYTES))
        raw = Path(path)
        row: dict | None = None
        if raw.is_absolute():
            resolved = raw.resolve()
            root = next((root for root in self.config.roots if resolved.is_relative_to(root.path)), None)
            if root is None:
                raise ValueError("path is outside the configured roots")
            rel = resolved.relative_to(root.path).as_posix()
            row = self._document_row(root.name, rel)
        else:
            rel = path.replace("\\", "/").lstrip("/")
            row = self._document_row(None, rel)
            if row is None:
                raise FileNotFoundError(f"document not in the catalog: {rel}")
            resolved = Path(row["path"]).resolve()
            root = next(root for root in self.config.roots if root.name == row["root"])
            if not resolved.is_relative_to(root.path):
                raise ValueError("catalog path is outside its configured root")

        if not resolved.is_file():
            raise FileNotFoundError(f"file is no longer present: {resolved}")

        category = row["category"] if row else resolved.suffix.lstrip(".").lower()
        stat = resolved.stat()
        payload = {
            "path": str(resolved),
            "rel": rel,
            "root": row["root"] if row else None,
            "category": category,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "status": row["status"] if row else None,
            "preview": None,
            "truncated": False,
            "note": None,
        }
        if category not in TEXT_CATEGORIES:
            payload["note"] = "binary format; open the original locally"
            return payload
        try:
            with resolved.open("r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(max_bytes + 1)
        except OSError as exc:
            raise OSError(f"cannot read {resolved}: {exc}") from exc
        payload["truncated"] = len(text) > max_bytes
        payload["preview"] = text[:max_bytes]
        return payload

    def stats(self) -> dict:
        self._refresh()
        counts = self.store.counts()
        meta = read_meta(self.store.db)
        size = sum(
            path.stat().st_size for path in self.config.storage.index.rglob("*") if path.is_file()
        )
        return {
            "documents": counts["documents"],
            "chunks": counts["chunks"],
            "model_id": meta.get("model_id"),
            "dim": int(meta.get("dim", "0")),
            "schema_version": meta.get("schema_version"),
            "built_at": meta.get("built_at"),
            "index_path": str(self.config.storage.index),
            "index_bytes": size,
            "roots": [{"name": root.name, "path": str(root.path)} for root in self.config.roots],
        }


_runtime: Tools | None = None
_runtime_lock = threading.Lock()


def get_tools() -> Tools:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                config = load_config(os.environ.get("RAG_CONFIG"))
                embedder = FastEmbedder(
                    model_name=config.embedding.model,
                    dim=config.embedding.dim,
                    cache_dir=config.storage.models,
                    batch=config.embedding.batch,
                    threads=config.embedding.threads,
                )
                _runtime = Tools(config, embedder)
    return _runtime


mcp = FastMCP("wsrag")


@mcp.tool()
def rag_search(
    query: str,
    limit: int = 8,
    scope: str | None = None,
    kind: str | None = None,
    path_prefix: str | None = None,
    rerank: bool = True,
) -> dict:
    """Search the local index with hybrid semantic and keyword retrieval."""
    return get_tools().search(query, limit, scope, kind, path_prefix, rerank)


@mcp.tool()
def rag_list_documents(
    scope: str | None = None,
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    """List indexed documents, optionally filtered by root or category."""
    return get_tools().list_documents(scope, kind, limit, offset)


@mcp.tool()
def rag_get_document(path: str, max_bytes: int = 4000) -> dict:
    """Return catalog metadata and a text preview for one indexed document."""
    return get_tools().get_document(path, max_bytes)


@mcp.tool()
def rag_stats() -> dict:
    """Return index counts, model identity, and size."""
    return get_tools().stats()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
