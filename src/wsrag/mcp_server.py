from __future__ import annotations

import json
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

    def _latest_sync(self) -> dict:
        result = {"latest_sync": None, "latest_sync_log": None, "sync_log_error": None}
        try:
            log = max(
                self.config.storage.logs.glob("sync-*.json"),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
                default=None,
            )
            if log is not None:
                result["latest_sync_log"] = str(log)
                summary = json.loads(log.read_text(encoding="utf-8"))
                if not isinstance(summary, dict) or not summary.get("generated_at"):
                    raise ValueError("sync log must contain an object with generated_at")
                result["latest_sync"] = summary
        except (OSError, ValueError) as exc:
            result["sync_log_error"] = str(exc)
        return result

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
            **self._latest_sync(),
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
    """Find relevant passages in indexed local files using combined semantic
    and keyword search. Use this first when you know a topic, question,
    symbol, or phrase but do not know which file contains the answer.

    Write a focused query with relevant names and technical terms.
    Optional filters narrow the search:
    - scope: an exact configured root name; use rag_stats to discover roots.
    - kind: a document category, such as markdown, html, notebooks, source,
      pdf, or office.
    - path_prefix: a root-relative file or directory path using forward
      slashes, not a glob or an absolute path. Matches that exact path
      and paths beneath it.
    - limit: maximum passage results, default 8, clamped to 1–50.
    - rerank: request relevance reranking; defaults to true.

    Results are ranked passages, not an exhaustive list of matching files
    or complete documents. Check the response's truncation indicator.
    Use a returned absolute path with rag_get_document for a live text
    preview, or read the original locally for complete content.

    Search reflects the indexed snapshot, not necessarily current disk
    content. No results does not prove a file or passage does not exist.
    """
    return get_tools().search(query, limit, scope, kind, path_prefix, rerank)


@mcp.tool()
def rag_list_documents(
    scope: str | None = None,
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    """Browse the indexed file catalog. Use this to discover indexed paths,
    inspect document status or errors, or enumerate files within a root
    or category. Use rag_search instead for questions about file contents.

    scope filters by exact configured root name; rag_stats lists roots.
    kind filters by document category, not file extension.
    Results are sorted by root-relative path.

    Pagination: offset is a zero-based document offset, default 0.
    limit defaults to 50 and is clamped to 1–200. The response includes
    total, offset, and limit; advance offset by limit to request the next
    page until the filtered total is covered.

    Each entry includes relative and absolute paths, root, category,
    status, chunk count, size, modification time, and any cataloged error.
    These are indexed metadata, not a fresh filesystem scan.
    """
    return get_tools().list_documents(scope, kind, limit, offset)


@mcp.tool()
def rag_get_document(path: str, max_bytes: int = 4000) -> dict:
    """Inspect one document's metadata and read a bounded preview from the
    current file on disk. Use this after rag_search or rag_list_documents
    when a passage alone is insufficient.

    Prefer the returned absolute path, especially when multiple roots
    may contain the same relative path. Catalog-relative paths are also
    accepted. Paths must resolve inside a configured root.

    Text previews are available for markdown, html, notebooks, and source.
    The preview is the beginning of the original UTF-8-decoded file:
    HTML and notebook content are not converted to readable prose.
    Other categories return metadata and a note to open the original
    locally, without a text preview.

    max_bytes defaults to 4000 and is clamped to 100–20000. Despite its
    name, the current implementation limits decoded characters, not bytes.
    Check truncated before treating the preview as complete. There is no
    offset parameter; use a local file-reading tool for later sections
    or full content.

    Preview content and filesystem size/mtime are live; catalog fields
    such as status may reflect an earlier indexing run.
    """
    return get_tools().get_document(path, max_bytes)


@mcp.tool()
def rag_stats() -> dict:
    """Inspect index document and chunk counts, embedding model and dimension,
    schema version, storage size/location, and configured root names/paths.
    Use this to discover valid scope values and inspect index configuration.

    IMPORTANT: built_at is the full-build timestamp, not the latest
    incremental-sync timestamp. An old built_at does not mean scheduled
    updates have stopped.

    latest_sync contains the newest sync log summary, selected by log file
    modification time. generated_at is the UTC sync start time; seconds is
    its elapsed duration. Counts include new, changed, unchanged, renamed,
    and deleted documents, chunks_added, chunks_deleted, and failed.
    Inspect failed and errors before treating that run as fully successful.
    A sync with no changes still confirms that a scan/sync ran.

    latest_sync_log identifies the source log. latest_sync is null when no
    log is available or the newest log cannot be read. sync_log_error
    explains read/parse failures; it is null otherwise. An unreadable newest
    log is not silently replaced with an older successful run.

    These logs describe completed sync calls, not scheduler health or an
    in-progress run. Calling this tool does not trigger a scan, sync, or
    rebuild.
    """
    return get_tools().stats()


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
