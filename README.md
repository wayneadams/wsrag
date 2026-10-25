# wsrag

A local semantic index over `C:\Users\Administrator\workspace` and the NinjaTrader `Custom` tree, with a stdio MCP search server for agents.

This is a machine-local tool. It is not packaged for distribution.

## Layout

- Code: `C:\Users\Administrator\workspace\rag-src`
- State: `C:\Users\Administrator\rag-state` (`config.yaml`, `index/`, `models/`, `logs/`)

The state directory is outside both indexed roots, so the index never walks itself. The repository is inside the workspace, so `rag-src/**` is excluded from the corpus except for its own source; `rag-src/eval/**` is excluded so the benchmark cannot retrieve its answer key.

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
uv run pytest
```

- `--dry-run` scans and reports the candidate set without parsing or embedding.
- `--parse` reads and chunks every admitted file and reports exact chunk and token counts without embedding.
- `sync` builds or incrementally updates the index. `--rebuild` drops the tables first.
- `sync` uses the Jina embedding model, LanceDB, and the exclusion list in `config.yaml`.
- `eval` runs the frozen 50-question set in `eval/questions.yaml` and reports hit@1, hit@5, MRR, and phrase@5.

## MCP

The server is stdio-only and loads the index lazily on the first tool call. Register it in the harness with the venv interpreter, not `uv run`, to avoid startup overhead:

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

Tools: `rag_search`, `rag_list_documents`, `rag_get_document`, `rag_stats`.

## Scheduled sync

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-task.ps1
powershell -ExecutionPolicy Bypass -File scripts\remove-task.ps1
```

The task runs `scripts\sync.cmd` daily at 03:00. A `sync.lock` in the index directory prevents concurrent runs; a stale lock whose PID is gone is removed automatically.

## Configuration

The live config is `C:\Users\Administrator\rag-state\config.yaml`. `config.example.yaml` is the versioned template. `RAG_CONFIG` or `--config` can point elsewhere.

The exclusion list comes from the corpus inventory: large data trees, virtualenvs, build output, generated agent runs, and the junction to the NinjaTrader tree are excluded. Every change to it should be followed by `sync --dry-run`.

## State

- `index/` — LanceDB `chunks`, `documents`, and `meta` tables plus the full-text index.
- `models/` — FastEmbed model cache.
- `logs/` — `dryrun-*.json`, `parse-*.json`, `sync-*.json`, `eval-*.json`.

The index is a derived artifact. Delete it and run `wsrag sync --rebuild` to reconstruct it. Change the embedding model only with a rebuild; the meta table records the model and dimension, and the server refuses a mismatch.
