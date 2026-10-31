# wsrag

A local semantic index over `C:\Users\Administrator\workspace` and the NinjaTrader `Custom` tree, with a stdio MCP search server for agents.

This is a machine-local tool. It is not packaged for distribution.

## Current state

- 18,588 documents and 183,699 chunks across both roots.
- 713 MB on disk after compaction.
- Embeddings: `jinaai/jina-embeddings-v2-base-en`, 768 dimensions, FastEmbed ONNX on CPU.
- Reranker: `BAAI/bge-reranker-base`, top 50 candidates.
- Evaluation: 50 frozen questions, hit@1 0.800, hit@5 1.000, MRR 0.874, phrase@5 0.780. The gate is hit@5 ≥ 0.90 and MRR ≥ 0.85.

## Layout

- Code: `C:\Users\Administrator\workspace\rag-src`
- State: `C:\Users\Administrator\rag-state` (`config.yaml`, `index/`, `models/`, `logs/`)

The state directory is outside both indexed roots. The repository is inside the workspace, so `rag-src/eval/**` and generated duplicates are excluded from the corpus.

## Commands

```powershell
uv sync
uv run wsrag config
uv run wsrag sync --dry-run
uv run wsrag sync --parse
uv run wsrag sync
uv run wsrag sync --rebuild
uv run wsrag search "how does the sync detect a renamed file"
uv run wsrag eval
uv run wsrag status
uv run wsrag compact
uv run wsrag repair
uv run pytest
```

- `--dry-run` scans and reports the candidate set without parsing or embedding.
- `--parse` reads and chunks every admitted file and reports exact chunk and token counts without embedding.
- `sync` builds or incrementally updates the index. `--rebuild` drops the tables first.
- `repair` reconstructs document rows from existing chunks after an interrupted build.
- `eval` runs `eval/questions.yaml` and reports hit@1, hit@5, MRR, and phrase@5.
- `compact` compacts the tables and removes old LanceDB versions.

## Retrieval

Each search runs a dense leg and a full-text leg, fuses them with reciprocal-rank fusion (k = 60), reranks the top 50 with the cross-encoder, and returns one chunk per document. Scores combine the reranker, a filename-token prior (3.0), an RRF prior (1.0), and no heading prior. Results are trimmed to the 18 KB payload budget.

The path prior matters on this corpus: the six research briefs share vocabulary, and a query naming "design" or "account" should prefer the matching file. The heading prior was tested and removed because it displaced correct documents.

## MCP

The server is stdio-only and loads the index lazily on the first tool call. Register it with the venv interpreter:

```json
{
  "mcpServers": {
    "wsrag": {
      "command": "C:\\Users\\Administrator\\workspace\\rag-src\\.venv\\Scripts\\python.exe",
      "args": ["-m", "wsrag.mcp_server"],
      "env": { "RAG_CONFIG": "C:\\Users\\Administrator\\rag-state\\config.yaml" }
    }
  }
}
```

Tools: `rag_search`, `rag_list_documents`, `rag_get_document`, `rag_stats`. Verified end to end against the real index.

## Scheduled sync

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-task.ps1
powershell -ExecutionPolicy Bypass -File scripts\remove-task.ps1
```

The task runs `scripts\sync.cmd` every 15 minutes in a non-interactive background session, without opening a console window. It uses S4U logon for the installing account, so it can run while that account is logged out and does not store its password. An idle cycle walks and hashes the corpus without embedding anything; a cycle with changes embeds only those documents and rebuilds the full-text index. Expect up to 15 minutes of lag between saving a file and finding it through search. A `sync.lock` in the index directory prevents concurrent runs, and the task is set to ignore a new start while one is running; a stale lock whose PID is gone is removed automatically. Document rows are merged every 200 files, so an interrupted sync resumes instead of restarting.

## Configuration

The live config is `C:\Users\Administrator\rag-state\config.yaml`. `config.example.yaml` is the versioned template. `RAG_CONFIG` or `--config` can point elsewhere.

The exclusion list comes from the corpus inventory: large data trees, virtualenvs, build output, generated agent runs, vendored upstream libraries, and duplicate copies are excluded. `rag-src/eval/**` is excluded so the benchmark cannot retrieve its answer key. Every change to the list should be followed by `sync --dry-run`.

## State

- `index/` — LanceDB `chunks`, `documents`, and `meta` tables plus the full-text index.
- `models/` — FastEmbed model cache.
- `logs/` — `dryrun-*.json`, `parse-*.json`, `sync-*.json`, `eval-*.json`.

The index is a derived artifact. Delete it and run `wsrag sync --rebuild` to reconstruct it. Change the embedding model only with a rebuild; the meta table records the model and dimension, and the server refuses a mismatch.
