from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from wsrag.config import Chunking
from wsrag.readers import read_file


def test_markdown_heading_paths(tmp_path: Path):
    path = tmp_path / "a.md"
    path.write_text("# A\nintro text\n\n## B\ndetail text\n", encoding="utf-8")
    chunks = read_file(path, "markdown", Chunking())
    assert any(c.heading == "A" for c in chunks)
    assert any(c.heading == "A > B" for c in chunks)
    assert any("detail text" in c.text for c in chunks)


def test_html_heading_paths(tmp_path: Path):
    path = tmp_path / "a.html"
    path.write_text(
        "<html><body><h1>Top</h1><h2>Sub</h2><p>Hello <b>world</b>.</p></body></html>",
        encoding="utf-8",
    )
    chunks = read_file(path, "html", Chunking())
    assert any(c.heading == "Top > Sub" and "Hello" in c.text for c in chunks)


def test_notebook_cells(tmp_path: Path):
    path = tmp_path / "a.ipynb"
    notebook = new_notebook(
        cells=[new_markdown_cell("# N\nintro"), new_code_cell("print(1)")]
    )
    nbformat.write(notebook, path)
    chunks = read_file(path, "notebooks", Chunking())
    assert any(c.cell_type == "code" and c.cell_index == 1 and "print(1)" in c.text for c in chunks)
    assert any(c.cell_type == "markdown" and c.heading == "N" for c in chunks)


def test_code_declarations_keep_the_header_separate(tmp_path: Path):
    path = tmp_path / "a.py"
    path.write_text(
        '"""module doc"""\n\nclass A:\n    def f(self):\n        return 1\n',
        encoding="utf-8",
    )
    chunks = read_file(path, "source", Chunking())
    assert any("module doc" in c.text and "def f" not in c.text for c in chunks)
    assert any("def f" in c.text and c.start_line is not None for c in chunks)
