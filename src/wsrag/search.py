from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from fastembed.rerank.cross_encoder import TextCrossEncoder

from .config import Config
from .store import Store

STOPWORDS = {
    "what", "which", "how", "does", "did", "the", "for", "with", "from", "into",
    "that", "this", "are", "was", "were", "has", "have", "been", "and", "not",
    "instead", "about", "after", "before", "when", "where", "why", "who", "its",
    "their", "your", "you", "use", "used", "using", "one", "two", "can", "should",
}

MATCH_FIELDS = (
    "node_id", "doc_id", "root", "path", "rel", "category", "heading", "symbol",
    "cell_index", "cell_type", "page", "start_line", "end_line", "text", "token_count",
)


class SearchUnavailable(RuntimeError):
    pass


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass
class SearchResult:
    query: str
    matches: list[dict]
    truncated: bool
    took_ms: int
    reranked: bool

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "matches": self.matches,
            "truncated": self.truncated,
            "took_ms": self.took_ms,
            "reranked": self.reranked,
        }


class SearchEngine:
    def __init__(self, config: Config, embedder, reranker=None):
        self.config = config
        self.embedder = embedder
        if not config.storage.index.exists():
            raise SearchUnavailable(f"index not found: {config.storage.index}; run wsrag sync")
        self.store = Store.open(config, embedder.dim, embedder.model_id)
        if self.store.chunks.count_rows() == 0:
            raise SearchUnavailable("index is empty; run wsrag sync")
        self._reranker = reranker
        self._reranker_loaded = reranker is not None

    def _reranker_model(self):
        if not self._reranker_loaded:
            self._reranker = TextCrossEncoder(
                model_name=self.config.rerank.model,
                cache_dir=str(self.config.storage.models),
                threads=self.config.embedding.threads,
            )
            self._reranker_loaded = True
        return self._reranker

    @staticmethod
    def _where(scope: str | None, kind: str | None, path_prefix: str | None) -> str:
        clauses = []
        if scope:
            clauses.append(f"root = {_lit(scope)}")
        if kind:
            clauses.append(f"category = {_lit(kind)}")
        if path_prefix:
            prefix = path_prefix.rstrip("/")
            clauses.append(f"(rel = {_lit(prefix)} OR rel LIKE {_lit(prefix + '/%')})")
        return " AND ".join(clauses)

    @staticmethod
    def _rrf(lists: list[list[dict]], k: int) -> list[dict]:
        scores: dict[str, float] = {}
        rows: dict[str, dict] = {}
        for results in lists:
            for rank, row in enumerate(results):
                node_id = row["node_id"]
                scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (k + rank + 1)
                rows[node_id] = row
        ordered = sorted(scores, key=lambda node_id: scores[node_id], reverse=True)
        return [rows[node_id] for node_id in ordered]

    @staticmethod
    def _path_overlap(query: str, rel: str) -> int:
        tokens = {token for token in re.findall(r"[a-z0-9]{3,}", query.lower()) if token not in STOPWORDS}
        rel_lower = rel.lower()
        return sum(1 for token in tokens if token in rel_lower)

    @staticmethod
    def _diversify(matches: list[dict], limit: int, per_doc: int) -> list[dict]:
        counts: dict[str, int] = {}
        out: list[dict] = []
        for match in matches:
            doc_id = match["doc_id"]
            if counts.get(doc_id, 0) >= per_doc:
                continue
            counts[doc_id] = counts.get(doc_id, 0) + 1
            out.append(match)
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _match(row: dict, score: float) -> dict:
        match = {field: row[field] for field in MATCH_FIELDS if field in row}
        match["score"] = round(float(score), 6)
        return match

    def search(
        self,
        query: str,
        limit: int | None = None,
        scope: str | None = None,
        kind: str | None = None,
        path_prefix: str | None = None,
        rerank: bool | None = None,
    ) -> SearchResult:
        if not query.strip():
            raise ValueError("query must not be empty")
        started = time.perf_counter()
        limit = limit or self.config.search.limit
        where = self._where(scope, kind, path_prefix)

        vector = self.embedder.embed_query(query)
        dense_query = self.store.chunks.search(vector).limit(self.config.search.dense_k)
        if where:
            dense_query = dense_query.where(where)
        dense = dense_query.to_list()

        try:
            fts_query = self.store.chunks.search(query, query_type="fts").limit(self.config.search.fts_k)
            if where:
                fts_query = fts_query.where(where)
            fts = fts_query.to_list()
        except Exception:  # noqa: BLE001 - a malformed FTS query falls back to dense
            fts = []

        fused = self._rrf([dense, fts], self.config.search.rrf_k)
        rrf_strength = {
            row["node_id"]: 1.0 / (self.config.search.rrf_k + rank + 1)
            for rank, row in enumerate(fused)
        }
        max_rrf = max(rrf_strength.values(), default=1.0)
        use_rerank = self.config.rerank.enabled if rerank is None else rerank
        reranked = False
        if use_rerank and fused:
            candidates = fused[: self.config.rerank.candidates]
            scores = list(
                self._reranker_model().rerank(query, [row["text"] for row in candidates], batch_size=16)
            )
            pairs = sorted(zip(scores, candidates), key=lambda item: item[0], reverse=True)
            fused = [row for _, row in pairs]
            reranked = True
            boost = self.config.search.path_boost
            heading_boost = self.config.search.heading_boost
            prior = self.config.search.rrf_prior
            scored = [
                self._match(
                    row,
                    score
                    + boost * self._path_overlap(query, row["rel"])
                    + heading_boost * self._path_overlap(query, row.get("heading", ""))
                    + prior * rrf_strength.get(row["node_id"], 0.0) / max_rrf,
                )
                for score, row in pairs
            ]
            scored.sort(key=lambda match: match["score"], reverse=True)
        else:
            scored = [self._match(row, 1.0 / (self.config.search.rrf_k + rank + 1)) for rank, row in enumerate(fused)]

        matches = self._diversify(scored, limit, self.config.search.per_doc)
        budget = self.config.search.payload_bytes - 256
        truncated = False
        encoded = json.dumps({"query": query, "matches": matches}, ensure_ascii=False).encode("utf-8")
        while len(encoded) > budget and len(matches) > 1:
            matches.pop()
            truncated = True
            encoded = json.dumps({"query": query, "matches": matches}, ensure_ascii=False).encode("utf-8")

        return SearchResult(
            query=query,
            matches=matches,
            truncated=truncated,
            took_ms=int((time.perf_counter() - started) * 1000),
            reranked=reranked,
        )
