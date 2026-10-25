import hashlib
from pathlib import Path

import numpy as np

from wsrag.build import build
from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.evaluation import evaluate, load_questions
from wsrag.search import SearchEngine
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


def test_question_set_is_frozen_and_valid():
    questions = load_questions()
    assert len(questions) == 50
    assert len({item["id"] for item in questions}) == 50


def test_evaluate_reports_path_and_phrase_ranks(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\nzebracorn prose\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("zebracorn = 1\n", encoding="utf-8")
    config = Config(
        path=tmp_path / "config.yaml",
        roots=(Root("t", tmp_path),),
        scan=Scan(max_file_mb=10, keep_dotdirs=(), universal_excludes=(), excludes={"t": ()}),
        include=Include(),
        chunking=Chunking(),
        embedding=Embedding(model="fake-embedder", dim=8),
        rerank=Rerank(enabled=False),
        search=Search(),
        storage=Storage(tmp_path / "index", tmp_path / "models", tmp_path / "logs"),
        raw={},
    )
    hits = [hit for scanned in scan(config).roots for hit in scanned.admitted]
    build(config, hits, FakeEmbedder(), rebuild=True)
    engine = SearchEngine(config, FakeEmbedder())

    questions = [
        {"id": "q1", "question": "zebracorn prose", "rel": "a.md", "phrase": "zebracorn"},
        {"id": "q2", "question": "zebracorn assignment", "rel": "b.py", "phrase": "zebracorn"},
    ]
    result = evaluate(engine, questions, limit=5, rerank=False)
    assert result.hit5 == 1.0
    assert result.phrase5 == 1.0
    assert result.mrr > 0
    assert len(result.details) == 2
