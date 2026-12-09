from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path.home() / "rag-state" / "config.yaml"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Root:
    name: str
    path: Path


@dataclass(frozen=True)
class Include:
    markdown: bool = True
    html: bool = True
    notebooks: bool = True
    pdf: bool = True
    office: bool = True
    source: bool = True
    structured_data: bool = False
    secrets: bool = False


@dataclass(frozen=True)
class Scan:
    max_file_mb: int
    keep_dotdirs: tuple[str, ...]
    universal_excludes: tuple[str, ...]
    excludes: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Chunking:
    tokens: int = 512
    overlap: int = 64
    html_tokens: int = 700
    notebook_cell_tokens: int = 1200
    code_tokens: int = 900
    notebook_outputs: bool = False


@dataclass(frozen=True)
class Embedding:
    model: str = "jinaai/jina-embeddings-v2-base-en"
    dim: int = 768
    batch: int = 32
    threads: int = 64
    workers: int = 1
    worker_threads: int = 8


@dataclass(frozen=True)
class Rerank:
    enabled: bool = True
    model: str = "jinaai/jina-reranker-v1-turbo-en"
    candidates: int = 40


@dataclass(frozen=True)
class Search:
    dense_k: int = 100
    fts_k: int = 100
    rrf_k: int = 60
    limit: int = 8
    payload_bytes: int = 18000
    per_doc: int = 1
    path_boost: float = 1.5
    heading_boost: float = 2.0
    rrf_prior: float = 1.0


@dataclass(frozen=True)
class Storage:
    index: Path
    models: Path
    logs: Path


@dataclass(frozen=True)
class Config:
    path: Path
    roots: tuple[Root, ...]
    scan: Scan
    include: Include
    chunking: Chunking
    embedding: Embedding
    rerank: Rerank
    search: Search
    storage: Storage
    raw: dict[str, Any]
    questions: Path | None = None


def _path(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field} must be a non-empty path string")
    return Path(value).expanduser().resolve()


def _strings(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{field} must be a list of strings")
    return tuple(value)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    resolved = Path(path or os.environ.get("RAG_CONFIG") or DEFAULT_CONFIG)
    if not resolved.is_file():
        raise ConfigError(
            f"config not found: {resolved}\n"
            "Copy config.example.yaml to ~/rag-state/config.yaml, "
            "or set RAG_CONFIG."
        )
    data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("config root must be a mapping")

    roots_raw = data.get("roots")
    if not isinstance(roots_raw, list) or not roots_raw:
        raise ConfigError("roots must be a non-empty list")
    roots: list[Root] = []
    for i, item in enumerate(roots_raw):
        if not isinstance(item, dict):
            raise ConfigError(f"roots[{i}] must be a mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"roots[{i}].name must be a non-empty string")
        root_path = _path(item.get("path"), f"roots[{i}].path")
        if not root_path.is_dir():
            raise ConfigError(f"root does not exist: {root_path}")
        roots.append(Root(name=name.strip(), path=root_path))
    names = [r.name for r in roots]
    if len(set(names)) != len(names):
        raise ConfigError(f"duplicate root names: {names}")

    storage_raw = data.get("storage")
    if not isinstance(storage_raw, dict):
        raise ConfigError("storage must be a mapping")
    storage = Storage(
        index=_path(storage_raw.get("index"), "storage.index"),
        models=_path(storage_raw.get("models"), "storage.models"),
        logs=_path(storage_raw.get("logs"), "storage.logs"),
    )

    scan_raw = data.get("scan") or {}
    if not isinstance(scan_raw, dict):
        raise ConfigError("scan must be a mapping")
    max_mb = scan_raw.get("max_file_mb", 100)
    if not isinstance(max_mb, int) or max_mb <= 0:
        raise ConfigError("scan.max_file_mb must be a positive integer")
    excludes_raw = scan_raw.get("excludes") or {}
    if not isinstance(excludes_raw, dict):
        raise ConfigError("scan.excludes must be a mapping of root name to a list")
    excludes: dict[str, tuple[str, ...]] = {}
    for root in roots:
        patterns = excludes_raw.get(root.name, [])
        excludes[root.name] = _strings(patterns, f"scan.excludes.{root.name}")
    unknown = set(excludes_raw) - set(names)
    if unknown:
        raise ConfigError(f"scan.excludes names unknown roots: {sorted(unknown)}")

    include_raw = data.get("include") or {}
    if not isinstance(include_raw, dict):
        raise ConfigError("include must be a mapping")
    include_values: dict[str, bool] = {}
    for field_name in Include.__dataclass_fields__:
        if field_name in include_raw:
            value = include_raw[field_name]
            if not isinstance(value, bool):
                raise ConfigError(f"include.{field_name} must be true or false")
            include_values[field_name] = value
    include = Include(**include_values)

    scan = Scan(
        max_file_mb=max_mb,
        keep_dotdirs=_strings(scan_raw.get("keep_dotdirs", []), "scan.keep_dotdirs"),
        universal_excludes=_strings(scan_raw.get("universal_excludes", []), "scan.universal_excludes"),
        excludes=excludes,
    )
    chunking_raw = data.get("chunking") or {}
    if not isinstance(chunking_raw, dict):
        raise ConfigError("chunking must be a mapping")
    chunking = Chunking(
        tokens=int(chunking_raw.get("tokens", 512)),
        overlap=int(chunking_raw.get("overlap", 64)),
        html_tokens=int(chunking_raw.get("html_tokens", 700)),
        notebook_cell_tokens=int(chunking_raw.get("notebook_cell_tokens", 1200)),
        code_tokens=int(chunking_raw.get("code_tokens", 900)),
        notebook_outputs=bool(chunking_raw.get("notebook_outputs", False)),
    )
    if chunking.tokens <= 0 or chunking.overlap < 0 or chunking.overlap >= chunking.tokens:
        raise ConfigError("chunking.tokens must be positive and greater than chunking.overlap")

    embedding_raw = data.get("embedding") or {}
    if not isinstance(embedding_raw, dict):
        raise ConfigError("embedding must be a mapping")
    embedding = Embedding(
        model=str(embedding_raw.get("model", Embedding.model)),
        dim=int(embedding_raw.get("dim", Embedding.dim)),
        batch=int(embedding_raw.get("batch", Embedding.batch)),
        threads=int(embedding_raw.get("threads", Embedding.threads)),
        workers=int(embedding_raw.get("workers", Embedding.workers)),
        worker_threads=int(embedding_raw.get("worker_threads", Embedding.worker_threads)),
    )
    if min(embedding.dim, embedding.batch, embedding.threads, embedding.workers, embedding.worker_threads) <= 0:
        raise ConfigError("embedding dim, batch, threads, workers, and worker_threads must be positive")

    rerank_raw = data.get("rerank") or {}
    if not isinstance(rerank_raw, dict):
        raise ConfigError("rerank must be a mapping")
    rerank = Rerank(
        enabled=bool(rerank_raw.get("enabled", True)),
        model=str(rerank_raw.get("model", Rerank.model)),
        candidates=int(rerank_raw.get("candidates", Rerank.candidates)),
    )
    if rerank.candidates <= 0:
        raise ConfigError("rerank.candidates must be positive")

    search_raw = data.get("search") or {}
    if not isinstance(search_raw, dict):
        raise ConfigError("search must be a mapping")
    search = Search(
        dense_k=int(search_raw.get("dense_k", Search.dense_k)),
        fts_k=int(search_raw.get("fts_k", Search.fts_k)),
        rrf_k=int(search_raw.get("rrf_k", Search.rrf_k)),
        limit=int(search_raw.get("limit", Search.limit)),
        payload_bytes=int(search_raw.get("payload_bytes", Search.payload_bytes)),
        per_doc=int(search_raw.get("per_doc", Search.per_doc)),
        path_boost=float(search_raw.get("path_boost", Search.path_boost)),
        heading_boost=float(search_raw.get("heading_boost", Search.heading_boost)),
        rrf_prior=float(search_raw.get("rrf_prior", Search.rrf_prior)),
    )
    if min(search.dense_k, search.fts_k, search.rrf_k, search.limit, search.payload_bytes, search.per_doc) <= 0 or search.path_boost < 0 or search.heading_boost < 0 or search.rrf_prior < 0:
        raise ConfigError("search values must be positive")

    eval_raw = data.get("eval") or {}
    if not isinstance(eval_raw, dict):
        raise ConfigError("eval must be a mapping")
    questions = _path(eval_raw["questions"], "eval.questions") if "questions" in eval_raw else None

    return Config(
        path=resolved,
        roots=tuple(roots),
        scan=scan,
        include=include,
        chunking=chunking,
        embedding=embedding,
        rerank=rerank,
        search=search,
        storage=storage,
        questions=questions,
        raw=data,
    )
