from __future__ import annotations

import os
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .build import embed_text, hash_file
from .config import Config
from .readers import read_file
from .store import Store
from .walk import FileHit

CHUNK_FIELDS = {
    "node_id", "doc_id", "root", "path", "rel", "category", "heading", "symbol",
    "cell_index", "cell_type", "page", "start_line", "end_line", "text",
    "token_count", "content_hash", "model_id", "vector",
}


GROUP_CHUNKS = 1024


class SyncBusy(RuntimeError):
    pass


@dataclass
class SyncStats:
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    renamed: int = 0
    deleted: int = 0
    failed: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)
    generated_at: str = ""

    def summary(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "new": self.new,
            "changed": self.changed,
            "unchanged": self.unchanged,
            "renamed": self.renamed,
            "deleted": self.deleted,
            "failed": self.failed,
            "chunks_added": self.chunks_added,
            "chunks_deleted": self.chunks_deleted,
            "seconds": round(self.seconds, 2),
            "errors": self.errors,
        }


def _sql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _pid_alive(pid: int) -> bool:
    try:
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return str(pid) in result.stdout


@contextmanager
def sync_lock(index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)
    lock = index_dir / "sync.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text(encoding="utf-8").strip().splitlines()[0])
        except (OSError, ValueError):
            pid = -1
        if pid > 0 and _pid_alive(pid):
            raise SyncBusy(f"another sync is running (pid {pid}); remove {lock} only if that is stale")
        lock.unlink(missing_ok=True)
    lock.write_text(str(os.getpid()), encoding="utf-8")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _doc_row(hit: FileHit, content_hash: str, mtime: float, status: str, chunks: int, error: str | None, now: str) -> dict:
    return {
        "doc_id": f"{hit.root}|{hit.rel.casefold()}",
        "root": hit.root,
        "path": hit.path,
        "rel": hit.rel,
        "category": hit.category,
        "size": hit.size,
        "mtime": mtime,
        "content_hash": content_hash,
        "status": status,
        "chunks": chunks,
        "indexed_at": now,
        "error": error,
    }


def _merge_docs(store: Store, rows: list[dict]) -> None:
    for start in range(0, len(rows), 1000):
        batch = rows[start:start + 1000]
        merge = store.documents.merge_insert("doc_id")
        merge.when_matched_update_all()
        merge.when_not_matched_insert_all()
        merge.execute(batch)


def _chunk_rows(hit: FileHit, doc_id: str, content_hash: str, chunks, vectors, model_id: str) -> list[dict]:
    rows = []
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


def run_sync(config: Config, hits: list[FileHit], embedder, rebuild: bool = False) -> SyncStats:
    started = time.perf_counter()
    stats = SyncStats(generated_at=datetime.now(UTC).isoformat())
    now = stats.generated_at
    with sync_lock(config.storage.index):
        store = Store.open(config, embedder.dim, embedder.model_id, rebuild=rebuild)
        existing = {row["doc_id"]: row for row in store.documents.to_arrow().to_pylist()}
        candidates: dict[str, tuple[FileHit, str, float]] = {}
        for hit in hits:
            try:
                content_hash = hash_file(Path(hit.path))
                mtime = Path(hit.path).stat().st_mtime
            except OSError as exc:
                stats.failed += 1
                stats.errors.append({"path": hit.rel, "error": f"stat: {exc}"})
                row = _doc_row(hit, "", 0.0, "error", 0, str(exc), now)
                store.add_documents([row])
                continue
            candidates[f"{hit.root}|{hit.rel.casefold()}"] = (hit, content_hash, mtime)

        deleted_ids = set(existing) - set(candidates)
        new_ids = set(candidates) - set(existing)
        deleted_by_hash: dict[str, list[str]] = defaultdict(list)
        for doc_id in deleted_ids:
            row = existing[doc_id]
            if row["status"] == "indexed" and row["chunks"] > 0:
                deleted_by_hash[row["content_hash"]].append(doc_id)
        new_by_hash: dict[str, list[str]] = defaultdict(list)
        for doc_id in new_ids:
            new_by_hash[candidates[doc_id][1]].append(doc_id)

        renames: list[tuple[str, str]] = []
        renamed_new: set[str] = set()
        for content_hash, old_ids in deleted_by_hash.items():
            new_matches = new_by_hash.get(content_hash, [])
            if len(old_ids) == 1 and len(new_matches) == 1:
                renames.append((old_ids[0], new_matches[0]))

        for old_id, new_id in renames:
            hit, content_hash, mtime = candidates[new_id]
            rows = (
                store.chunks.search()
                .where(f"doc_id = {_sql(old_id)}")
                .limit(1_000_000)
                .to_list()
            )
            if not rows:
                continue
            updated = []
            for index, row in enumerate(rows):
                moved = {key: row[key] for key in CHUNK_FIELDS if key in row}
                moved.update(
                    {
                        "node_id": f"{new_id}#{index}",
                        "doc_id": new_id,
                        "root": hit.root,
                        "path": hit.path,
                        "rel": hit.rel,
                    }
                )
                updated.append(moved)
            store.chunks.delete(f"doc_id = {_sql(old_id)}")
            store.add_chunks(updated)
            store.documents.delete(f"doc_id = {_sql(old_id)}")
            previous = existing[old_id]
            store.add_documents(
                [
                    {
                        "doc_id": new_id,
                        "root": hit.root,
                        "path": hit.path,
                        "rel": hit.rel,
                        "category": hit.category,
                        "size": hit.size,
                        "mtime": mtime,
                        "content_hash": content_hash,
                        "status": "indexed",
                        "chunks": previous["chunks"],
                        "indexed_at": now,
                        "error": None,
                    }
                ]
            )
            deleted_ids.discard(old_id)
            new_ids.discard(new_id)
            existing[new_id] = {
                "doc_id": new_id, "content_hash": content_hash, "status": "indexed",
                "chunks": previous["chunks"], "mtime": mtime,
            }
            renamed_new.add(new_id)
            stats.renamed += 1

        for doc_id in sorted(deleted_ids):
            store.chunks.delete(f"doc_id = {_sql(doc_id)}")
            store.documents.delete(f"doc_id = {_sql(doc_id)}")
            stats.chunks_deleted += int(existing[doc_id].get("chunks") or 0)
            stats.deleted += 1

        pending_docs: list[dict] = []
        group: list[tuple[str, FileHit, str, float, dict | None, list]] = []
        group_chunks = 0
        next_progress = 500

        def error_row(hit: FileHit, old: dict | None, content_hash: str, mtime: float, message: str) -> dict:
            return _doc_row(
                hit,
                old["content_hash"] if old else content_hash,
                old["mtime"] if old else mtime,
                "error",
                int(old["chunks"]) if old else 0,
                message,
                now,
            )

        def flush_group() -> None:
            nonlocal group_chunks, next_progress
            texts = [embed_text(chunk) for *_, chunks in group for chunk in chunks]
            try:
                vectors = embedder.embed_documents(texts)
            except Exception as exc:  # noqa: BLE001
                message = f"embed: {type(exc).__name__}: {exc}"
                for doc_id, hit, content_hash, mtime, old, _ in group:
                    stats.failed += 1
                    stats.errors.append({"path": hit.rel, "error": message})
                    pending_docs.append(error_row(hit, old, content_hash, mtime, message))
                group.clear()
                group_chunks = 0
                return

            rows: list[dict] = []
            offset = 0
            for doc_id, hit, content_hash, mtime, old, chunks in group:
                file_vectors = vectors[offset:offset + len(chunks)]
                offset += len(chunks)
                store.chunks.delete(f"doc_id = {_sql(doc_id)}")
                rows.extend(_chunk_rows(hit, doc_id, content_hash, chunks, file_vectors, embedder.model_id))
                pending_docs.append(_doc_row(hit, content_hash, mtime, "indexed" if chunks else "empty", len(chunks), None, now))
                stats.chunks_added += len(chunks)
                if old is not None:
                    stats.chunks_deleted += int(old.get("chunks") or 0)
                    stats.changed += 1
                else:
                    stats.new += 1
            store.add_chunks(rows)
            group.clear()
            group_chunks = 0
            processed = stats.new + stats.changed + stats.failed
            if processed >= next_progress:
                print(f"progress {processed:,} files  {stats.chunks_added:,} chunks", flush=True)
                next_progress = processed + 500
            if len(pending_docs) >= 200:
                _merge_docs(store, pending_docs)
                pending_docs.clear()

        for doc_id in sorted((new_ids | (set(candidates) & set(existing))) - renamed_new):
            hit, content_hash, mtime = candidates[doc_id]
            old = existing.get(doc_id)
            if (
                old is not None
                and old["content_hash"] == content_hash
                and old["status"] in ("indexed", "empty")
                and (old["status"] == "empty" or int(old["chunks"]) > 0)
            ):
                stats.unchanged += 1
                continue

            try:
                chunks = read_file(Path(hit.path), hit.category, config.chunking)
            except Exception as exc:  # noqa: BLE001
                stats.failed += 1
                message = f"{type(exc).__name__}: {exc}"
                stats.errors.append({"path": hit.rel, "error": message})
                pending_docs.append(error_row(hit, old, content_hash, mtime, message))
                continue

            # Embed many files together so a worker pool has enough chunks to spread.
            group.append((doc_id, hit, content_hash, mtime, old, chunks))
            group_chunks += len(chunks)
            if group_chunks >= GROUP_CHUNKS:
                flush_group()

        if group:
            flush_group()
        _merge_docs(store, pending_docs)

        if stats.chunks_added or stats.chunks_deleted or stats.renamed:
            store.finish()
    stats.seconds = time.perf_counter() - started
    return stats
