from __future__ import annotations

import fnmatch
from pathlib import Path

from .config import Include

CATEGORY_EXT: dict[str, set[str]] = {
    "markdown": {".md", ".mdx", ".rst", ".txt"},
    "html": {".html", ".htm", ".xhtml"},
    "notebooks": {".ipynb"},
    "pdf": {".pdf"},
    "office": {".docx", ".pptx", ".odt", ".epub", ".rtf"},
    "source": {
        ".py", ".cs", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".kt",
        ".c", ".cpp", ".h", ".hpp", ".sh", ".ps1", ".sql", ".rb", ".php", ".swift",
        ".lua", ".scala", ".dart",
    },
    "structured_data": {".csv", ".tsv", ".json", ".jsonl", ".xml", ".xlsx", ".xls", ".parquet"},
}

TEXT_CATEGORIES = {"markdown", "html", "notebooks", "source"}

SECRET_PATTERNS = (
    ".env",
    "*.env",
    "*.pem",
    "*.key",
    "*.pfx",
    "*.p12",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    "credentials*",
)


def raw_category(path: Path | str) -> str | None:
    ext = Path(path).suffix.lower()
    for category, extensions in CATEGORY_EXT.items():
        if ext in extensions:
            return category
    return None


def category_for(path: Path | str, include: Include) -> str | None:
    category = raw_category(path)
    if category is None or not getattr(include, category):
        return None
    return category


def is_secret_name(name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatch(lowered, pattern.lower()) for pattern in SECRET_PATTERNS)


def looks_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            chunk = handle.read(4096)
    except OSError:
        return True
    return b"\x00" in chunk
