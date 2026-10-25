from pathlib import Path

from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.parse import parse_hits
from wsrag.walk import scan


def test_parse_hits_counts_chunks_and_tokens(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\ntext here\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    config = Config(
        path=tmp_path / "config.yaml",
        roots=(Root("t", tmp_path),),
        scan=Scan(max_file_mb=10, keep_dotdirs=(), universal_excludes=(), excludes={"t": ()}),
        include=Include(),
        chunking=Chunking(),
        embedding=Embedding(),
        rerank=Rerank(),
        search=Search(),
        storage=Storage(tmp_path / "index", tmp_path / "models", tmp_path / "logs"),
        raw={},
    )
    scanned = scan(config)
    hits = [hit for root in scanned.roots for hit in root.admitted]
    result = parse_hits(hits, config.chunking)
    assert result.files_parsed == 2
    assert result.files_failed == 0
    assert result.chunks >= 2
    assert result.tokens > 0
    assert result.errors == []
    summary = result.summary()
    assert summary["chunks"] == result.chunks
