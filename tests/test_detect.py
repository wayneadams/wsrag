from pathlib import Path

from wsrag.config import Include
from wsrag.detect import category_for, is_secret_name, looks_binary, raw_category


def test_categories():
    include = Include()
    assert category_for("a.md", include) == "markdown"
    assert category_for("a.ipynb", include) == "notebooks"
    assert category_for("a.cs", include) == "source"
    assert category_for("a.pdf", include) == "pdf"
    assert category_for("a.png", include) is None


def test_structured_data_is_off_by_default():
    assert raw_category("a.csv") == "structured_data"
    assert category_for("a.csv", Include()) is None
    assert category_for("a.csv", Include(structured_data=True)) == "structured_data"


def test_secret_names():
    assert is_secret_name(".env")
    assert is_secret_name("prod.env")
    assert is_secret_name("id_rsa")
    assert is_secret_name("server.pem")
    assert not is_secret_name("environment.md")


def test_binary_sniff(tmp_path: Path):
    text = tmp_path / "a.md"
    text.write_text("hello", encoding="utf-8")
    binary = tmp_path / "b.md"
    binary.write_bytes(b"hello\x00world")
    assert not looks_binary(text)
    assert looks_binary(binary)
