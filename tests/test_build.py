import hashlib
from pathlib import Path

import numpy as np

from wsrag.build import build
from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.store import Store, read_meta, repair_documents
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
        rerank=Rerank(),
        search=Search(),
        storage=Storage(root / "index", root / "models", root / "logs"),
        raw={},
    )


def test_build_writes_chunks_documents_and_meta(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\ntext here\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    config = _config(tmp_path)
    hits = [hit for root in scan(config).roots for hit in root.admitted]

    stats = build(config, hits, FakeEmbedder(), rebuild=True)
    assert stats.files == 2
    assert stats.chunks >= 2
    assert stats.files_failed == 0

    store = Store.open(config, 8, "fake-embedder")
    counts = store.counts()
    assert counts["documents"] == 2
    assert counts["chunks"] == stats.chunks
    meta = read_meta(store.db)
    assert meta["model_id"] == "fake-embedder"
    assert meta["dim"] == "8"


def test_rebuild_drops_previous_rows(tmp_path: Path):
    path = tmp_path / "a.md"
    path.write_text("# A\none\n", encoding="utf-8")
    config = _config(tmp_path)
    hits = [hit for root in scan(config).roots for hit in root.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)
    first = Store.open(config, 8, "fake-embedder").counts()

    path.write_text("# A\ntwo\nthree\n", encoding="utf-8")
    hits = [hit for root in scan(config).roots for hit in root.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)
    second = Store.open(config, 8, "fake-embedder").counts()
    assert second["documents"] == 1
    assert first["documents"] == 1


def test_repair_documents_from_chunks(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\ntext here\n", encoding="utf-8")
    config = _config(tmp_path)
    hits = [hit for root in scan(config).roots for hit in root.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)

    store = Store.open(config, 8, "fake-embedder")
    store.documents.delete("doc_id != ''")
    assert store.documents.count_rows() == 0

    repaired = repair_documents(config)
    assert repaired == 1
    store = Store.open(config, 8, "fake-embedder")
    assert store.documents.count_rows() == 1