from pathlib import Path

from wsrag.config import Chunking, Config, Embedding, Include, Rerank, Root, Scan, Search, Storage
from wsrag.walk import scan


def _write(root: Path, rel: str, content: bytes | str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _config(root: Path) -> Config:
    return Config(
        path=root / "config.yaml",
        roots=(Root("t", root),),
        scan=Scan(
            max_file_mb=1,
            keep_dotdirs=(".agents",),
            universal_excludes=("**/node_modules/**",),
            excludes={"t": ("project/experiments/**", "eval/**", "skip.md")},
        ),
        include=Include(),
        chunking=Chunking(),
        embedding=Embedding(),
        rerank=Rerank(),
        search=Search(),
        storage=Storage(root / "index", root / "models", root / "logs"),
        raw={},
    )


def test_scan_admits_and_prunes(tmp_path: Path):
    _write(tmp_path, "keep/a.md", "# a")
    _write(tmp_path, "keep/b.py", "print(1)")
    _write(tmp_path, "keep/image.png", b"\x89PNG")
    _write(tmp_path, "keep/.env", "SECRET=1")
    _write(tmp_path, "keep/bin.md", b"hello\x00world")
    _write(tmp_path, "big.md", "x" * (1024 * 1024 + 10))
    _write(tmp_path, "node_modules/x.md", "# x")
    _write(tmp_path, ".agents/memory.md", "# memory")
    _write(tmp_path, ".git/ignored.md", "# ignored")
    _write(tmp_path, "project/experiments/e.md", "# experiment")
    _write(tmp_path, "project/keep/f.txt", "text")
    _write(tmp_path, "eval/q.md", "# question")
    _write(tmp_path, "skip.md", "# skip")

    result = scan(_config(tmp_path))
    assert len(result.roots) == 1
    root = result.roots[0]
    admitted = {hit.rel for hit in root.admitted}

    assert admitted == {
        "keep/a.md",
        "keep/b.py",
        ".agents/memory.md",
        "project/keep/f.txt",
    }
    assert root.skipped["extension"] == 1
    assert root.skipped["secret"] == 1
    assert root.skipped["binary"] == 1
    assert root.skipped["oversize"] == 1
    assert root.skipped["dotdir"] == 1
    assert root.skipped["rule"] == 4
    assert root.rule_hits["**/node_modules/**"] == 1
    assert root.rule_hits["project/experiments/**"] == 1
    assert root.rule_hits["eval/**"] == 1
    assert root.rule_hits["skip.md"] == 1


def test_categories_and_bytes(tmp_path: Path):
    _write(tmp_path, "a.md", "12345")
    _write(tmp_path, "b.ipynb", "{}")
    result = scan(_config(tmp_path))
    root = result.roots[0]
    assert root.by_category["markdown"] == 1
    assert root.by_category["notebooks"] == 1
    assert root.bytes == 7
    totals = result.summary()["totals"]
    assert totals["admitted"] == 2
    assert totals["text_bytes"] == 7
