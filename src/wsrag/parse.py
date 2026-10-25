from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import Chunking
from .readers import Chunk, read_file
from .walk import FileHit


@dataclass
class ParseError:
    root: str
    rel: str
    error: str


@dataclass
class ParseResult:
    files_parsed: int = 0
    files_failed: int = 0
    chunks: int = 0
    tokens: int = 0
    chunks_by_category: Counter = field(default_factory=Counter)
    tokens_by_category: Counter = field(default_factory=Counter)
    files_by_category: Counter = field(default_factory=Counter)
    chunks_by_project: Counter = field(default_factory=Counter)
    errors: list[ParseError] = field(default_factory=list)
    generated_at: str = ""

    def summary(self) -> dict:
        return {
            "generated_at": self.generated_at,
            "files_parsed": self.files_parsed,
            "files_failed": self.files_failed,
            "chunks": self.chunks,
            "tokens": self.tokens,
            "chunks_by_category": dict(self.chunks_by_category),
            "tokens_by_category": dict(self.tokens_by_category),
            "files_by_category": dict(self.files_by_category),
            "chunks_by_project": dict(self.chunks_by_project),
            "errors": [{"root": e.root, "path": e.rel, "error": e.error} for e in self.errors],
        }


def parse_hits(hits: list[FileHit], chunking: Chunking) -> ParseResult:
    result = ParseResult(generated_at=datetime.now(UTC).isoformat())
    for hit in hits:
        try:
            chunks: list[Chunk] = read_file(Path(hit.path), hit.category, chunking)
        except Exception as exc:  # noqa: BLE001 - report the parser failure and continue
            result.files_failed += 1
            result.errors.append(ParseError(hit.root, hit.rel, f"{type(exc).__name__}: {exc}"))
            continue
        result.files_parsed += 1
        result.files_by_category[hit.category] += 1
        result.chunks += len(chunks)
        result.chunks_by_category[hit.category] += len(chunks)
        chunk_tokens = sum(chunk.token_count for chunk in chunks)
        result.tokens += chunk_tokens
        result.tokens_by_category[hit.category] += chunk_tokens
        result.chunks_by_project[hit.rel.split("/")[0]] += len(chunks)
    return result
