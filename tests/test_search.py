import hashlib
from pathlib import Path

import numpy as np
import pytest

from wsrag.build import build
from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.search import SearchEngine, SearchUnavailable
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


def _config(root: Path, payload_bytes: int = 18000) -> Config:
    return Config(
        path=root / "config.yaml",
        roots=(Root("t", root),),
        scan=Scan(max_file_mb=10, keep_dotdirs=(), universal_excludes=(), excludes={"t": ()}),
        include=Include(),
        chunking=Chunking(),
        embedding=Embedding(model="fake-embedder", dim=8),
        rerank=Rerank(enabled=False),
        search=Search(payload_bytes=payload_bytes),
        storage=Storage(root / "index", root / "models", root / "logs"),
        raw={},
    )


def _build(root: Path, config: Config) -> None:
    hits = [hit for scanned in scan(config).roots for hit in scanned.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)


def test_hybrid_finds_an_exact_token(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\nordinary prose\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def f():\n    return 'zebracorn'\n", encoding="utf-8")
    config = _config(tmp_path)
    _build(tmp_path, config)

    result = SearchEngine(config, FakeEmbedder()).search("zebracorn")
    assert result.matches
    assert result.matches[0]["rel"] == "b.py"
    assert result.reranked is False


def test_filters_apply(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\nzebracorn prose\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("zebracorn = 1\n", encoding="utf-8")
    config = _config(tmp_path)
    _build(tmp_path, config)
    engine = SearchEngine(config, FakeEmbedder())

    docs = engine.search("zebracorn", kind="markdown")
    assert {m["rel"] for m in docs.matches} == {"a.md"}
    code = engine.search("zebracorn", kind="source")
    assert {m["rel"] for m in code.matches} == {"b.py"}
    scoped = engine.search("zebracorn", scope="t")
    assert scoped.matches


def test_payload_budget_truncates(tmp_path: Path):
    for index in range(4):
        (tmp_path / f"{index}.md").write_text("# H\n" + ("zebracorn " * 400), encoding="utf-8")
    config = _config(tmp_path, payload_bytes=900)
    _build(tmp_path, config)
    result = SearchEngine(config, FakeEmbedder()).search("zebracorn", limit=4)
    assert result.matches
    assert result.truncated is True
    assert len(result.matches) < 4


def test_empty_query_and_missing_index(tmp_path: Path):
    config = _config(tmp_path)
    with pytest.raises(SearchUnavailable):
        SearchEngine(config, FakeEmbedder())
    (tmp_path / "a.md").write_text("# A\none\\n", encoding="utf-8")
    _build(tmp_path, config)
    engine = SearchEngine(config, FakeEmbedder())
    with pytest.raises(ValueError):
        engine.search("  ")
