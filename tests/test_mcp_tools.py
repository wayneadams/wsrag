import hashlib
import json
import os
import sys
from pathlib import Path

import anyio
import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from wsrag.build import build
from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.mcp_server import Tools
from wsrag.sync import run_sync
from wsrag.walk import scan


class FakeEmbedder:
    model_id = "fake-embedder"
    dim = 8

    def _vector(self, text: str) -> np.ndarray:
        raw = hashlib.sha256(text.encode("utf-8")).digest()[: self.dim]
        vector = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def _config(root: Path) -> Config:
    return Config(
        path=root / "config.yaml",
        roots=(Root("t", root),),
        scan=Scan(max_file_mb=10, keep_dotdirs=(), universal_excludes=(), excludes={"t": ()}),
        include=Include(),
        chunking=Chunking(),
        embedding=Embedding(model="fake-embedder", dim=8),
        rerank=Rerank(enabled=False),
        search=Search(),
        storage=Storage(root / "index", root / "models", root / "logs"),
        raw={},
    )


def _tools(root: Path) -> Tools:
    (root / "a.md").write_text("# A\nzebracorn prose\n", encoding="utf-8")
    (root / "b.py").write_text("zebracorn = 1\n", encoding="utf-8")
    config = _config(root)
    hits = [hit for scanned in scan(config).roots for hit in scanned.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)
    return Tools(config, FakeEmbedder())


def test_tools_search_list_get_stats(tmp_path: Path):
    tools = _tools(tmp_path)
    result = tools.search("zebracorn", limit=5)
    assert result["matches"]
    assert {match["rel"] for match in result["matches"]} >= {"a.md"}

    listed = tools.list_documents(kind="source")
    assert {document["rel"] for document in listed["documents"]} == {"b.py"}

    document = tools.get_document("a.md")
    assert document["preview"].startswith("# A")
    assert document["truncated"] is False

    stats = tools.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 2
    assert stats["model_id"] == "fake-embedder"
    assert stats["latest_sync"] is None
    assert stats["latest_sync_log"] is None
    assert stats["sync_log_error"] is None


def test_stats_reports_latest_sync_log(tmp_path: Path):
    tools = _tools(tmp_path)
    logs = tools.config.storage.logs
    logs.mkdir(parents=True, exist_ok=True)
    older = logs / "sync-20261101-014800.json"
    older.write_text(json.dumps({"generated_at": "2026-11-01T08:48:00+00:00"}), encoding="utf-8")
    # The local filename can sort earlier across a daylight-saving transition.
    latest = logs / "sync-20261101-010300.json"
    summary = {
        "generated_at": "2026-11-01T09:03:00+00:00",
        "new": 2, "changed": 1, "unchanged": 10, "renamed": 0,
        "deleted": 1, "failed": 1, "chunks_added": 39,
        "chunks_deleted": 2, "seconds": 26.08,
        "errors": [{"path": "bad.pdf", "error": "parse failed"}],
    }
    latest.write_text(json.dumps(summary), encoding="utf-8")
    os.utime(older, (1000, 1000))
    os.utime(latest, (2000, 2000))

    stats = tools.stats()
    assert stats["latest_sync"] == summary
    assert stats["latest_sync_log"] == str(latest)
    assert stats["sync_log_error"] is None


@pytest.mark.parametrize("content", ["{", "[]", "{}"])
def test_stats_reports_invalid_sync_log(tmp_path: Path, content: str):
    tools = _tools(tmp_path)
    logs = tools.config.storage.logs
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / "sync-20261108-214839.json"
    log.write_text(content, encoding="utf-8")

    stats = tools.stats()
    assert stats["documents"] == 2
    assert stats["latest_sync"] is None
    assert stats["latest_sync_log"] == str(log)
    assert stats["sync_log_error"]


def test_get_document_rejects_outside_paths(tmp_path: Path):
    tools = _tools(tmp_path)
    outside = tmp_path.parent / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError):
        tools.get_document(str(outside))
    with pytest.raises(FileNotFoundError):
        tools.get_document("missing.md")


def test_stdio_handshake_lists_tools(tmp_path: Path):
    async def handshake():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "wsrag.mcp_server"],
            env={**os.environ, "RAG_CONFIG": str(tmp_path / "missing.yaml")},
        )
        with anyio.fail_after(30):
            async with (
                stdio_client(params) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                listed = await session.list_tools()
                return {tool.name for tool in listed.tools}

    names = anyio.run(handshake)
    assert {"rag_search", "rag_list_documents", "rag_get_document", "rag_stats"} <= names


def test_tools_refresh_after_sync(tmp_path: Path):
    tools = _tools(tmp_path)
    (tmp_path / "c.md").write_text("# C\nquokkaport relay\n", encoding="utf-8")
    run_sync(tools.config, [hit for scanned in scan(tools.config).roots for hit in scanned.admitted], FakeEmbedder())
    result = tools.search("quokkaport")
    assert any(match["rel"] == "c.md" for match in result["matches"])
