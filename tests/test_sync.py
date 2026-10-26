import hashlib
from pathlib import Path

import numpy as np
import pytest

from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.store import Store
from wsrag.sync import SyncBusy, run_sync, sync_lock
from wsrag.walk import scan


class CountingEmbedder:
    model_id = "fake-embedder"
    dim = 8

    def __init__(self) -> None:
        self.calls = 0

    def _vector(self, text: str) -> np.ndarray:
        raw = hashlib.sha256(text.encode("utf-8")).digest()[: self.dim]
        vector = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        self.calls += 1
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
        rerank=Rerank(),
        search=Search(),
        storage=Storage(root / "index", root / "models", root / "logs"),
        raw={},
    )


def _hits(config: Config):
    return [hit for root in scan(config).roots for hit in root.admitted]


def test_sync_lifecycle(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\none\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    config = _config(tmp_path)
    embedder = CountingEmbedder()

    first = run_sync(config, _hits(config), embedder)
    assert (first.new, first.changed, first.unchanged, first.renamed, first.deleted) == (2, 0, 0, 0, 0)
    assert first.chunks_added > 0

    before = embedder.calls
    second = run_sync(config, _hits(config), embedder)
    assert (second.new, second.changed, second.unchanged, second.renamed, second.deleted) == (0, 0, 2, 0, 0)
    assert embedder.calls == before

    (tmp_path / "a.md").write_text("# A\ntwo\nthree\n", encoding="utf-8")
    changed = run_sync(config, _hits(config), embedder)
    assert (changed.new, changed.changed, changed.unchanged, changed.deleted) == (0, 1, 1, 0)
    assert embedder.calls == before + 1

    before = embedder.calls
    (tmp_path / "b2.py").write_text((tmp_path / "b.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "b.py").unlink()
    renamed = run_sync(config, _hits(config), embedder)
    assert (renamed.new, renamed.changed, renamed.unchanged, renamed.renamed, renamed.deleted) == (0, 0, 1, 1, 0)
    assert embedder.calls == before

    store = Store.open(config, 8, "fake-embedder")
    docs = store.documents.to_arrow().to_pylist()
    assert {row["rel"] for row in docs} == {"a.md", "b2.py"}

    (tmp_path / "b2.py").unlink()
    deleted = run_sync(config, _hits(config), embedder)
    assert (deleted.unchanged, deleted.deleted) == (1, 1)
    store = Store.open(config, 8, "fake-embedder")
    assert store.counts()["documents"] == 1


def test_parse_failure_marks_error(tmp_path: Path):
    (tmp_path / "bad.docx").write_bytes(b"not a docx")
    config = _config(tmp_path)
    stats = run_sync(config, _hits(config), CountingEmbedder())
    assert stats.failed == 1
    store = Store.open(config, 8, "fake-embedder")
    docs = store.documents.to_arrow().to_pylist()
    assert docs[0]["status"] == "error"
    assert docs[0]["chunks"] == 0


def test_lock_blocks_second_sync(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\none\n", encoding="utf-8")
    config = _config(tmp_path)
    with sync_lock(config.storage.index), pytest.raises(SyncBusy):
        run_sync(config, _hits(config), CountingEmbedder())


def test_empty_file_is_stable(tmp_path: Path):
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    config = _config(tmp_path)
    embedder = CountingEmbedder()
    first = run_sync(config, _hits(config), embedder)
    assert first.new == 1
    second = run_sync(config, _hits(config), embedder)
    assert second.unchanged == 1
    assert second.changed == 0