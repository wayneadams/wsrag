# wsrag

A local semantic index over your workspace folders, with a stdio MCP search server so coding agents can search prose, notes, and code by meaning. Everything runs on CPU on your own machine. No hosted service, no API key.

It was built for one Windows workstation and runs there every day, indexing a workspace of about 18,600 documents. The configuration is portable. The scheduled-sync scripts are Windows-specific.

## Quality gate

Retrieval changes ship only if they pass a frozen 50-question evaluation: hit@5 ≥ 0.90 and MRR ≥ 0.85. Each question names the file that should come back and a phrase that must appear in the retrieved text.

| Benchmark | Corpus | hit@1 | hit@5 | MRR | phrase@5 |
|---|---|---|---|---|---|
| Private: the author's workspace (gate set) | 18,588 documents, 183,699 chunks | 0.800 | 1.000 | 0.874 | 0.780 |
| Public: `eval/questions.yaml` | 767 Python PEP files, 7,913 chunks | 0.520 | 0.900 | 0.659 | 0.720 |

The retrieval parameters were tuned against the private set, which passes the gate. The public set was written afterwards and scored once, without retuning, to measure how the pipeline holds up on an unseen corpus. It reaches the hit@5 bar but not the MRR bar.

The public questions are paraphrased so that most share few words with their answer, and the PEPs share most of their vocabulary. The misses fall into two groups:

- **Ambiguous labels.** Some questions have more than one fair answer. "How can subinterpreters run truly in parallel?" returns PEP 554 and PEP 734 ahead of the labelled PEP 684, and the build-requirements question returns PEP 516, a competing proposal to the labelled PEP 518.
- **Real misses.** PEP 257 is not in the top five for docstring quoting, PEP 621 is missed for the `[project]` table, and PEP 678 is missed for `add_note`. Short, specific identifiers buried in long documents lose to longer documents with broader overlap.

A fix should be tuned on a development split and confirmed on held-out questions, not tuned against this set.

Reproduce the public result:

```powershell
git clone https://github.com/python/peps eval\corpus\peps
git -C eval\corpus\peps checkout 8cc5cd3069e7ee7c709a993379d3b46e941f830a
uv sync
uv run wsrag sync --config eval\config.peps.yaml
uv run wsrag eval --config eval\config.peps.yaml
```

## Retrieval

Each search runs a dense leg and a full-text leg, fuses them with reciprocal-rank fusion (k = 60), reranks the top 50 with a cross-encoder, and returns one chunk per document. Scores combine the reranker, a filename-token prior (3.0), an RRF prior (1.0), and no heading prior. Results are trimmed to an 18 KB payload budget so they fit in an agent's context.

- Embeddings: `jinaai/jina-embeddings-v2-base-en`, 768 dimensions, FastEmbed ONNX on CPU.
- Reranker: `BAAI/bge-reranker-base`, top 50 candidates.
- Storage: LanceDB, with its full-text index for the lexical leg.

The filename prior matters on a real workspace, where several notes share vocabulary and a query naming "design" or "account" should prefer the matching file. A heading prior was tested and removed because it displaced correct documents.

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
- `eval` runs the question set and reports hit@1, hit@5, MRR, and phrase@5. It uses `--questions`, then `eval.questions` from the config, then `eval/questions.yaml`.
- `compact` compacts the tables and removes old LanceDB versions.

## Setup

1. `uv sync` in this directory.
2. Copy `config.example.yaml` to `~/rag-state/config.yaml` and set your roots. `RAG_CONFIG` or `--config` can point elsewhere.
3. Run `uv run wsrag sync --dry-run` and adjust the exclusions until the candidate set looks right.
4. Run `uv run wsrag sync`.

Keep the state directory outside every indexed root. If this repository sits inside an indexed root, exclude its `eval/**` so the benchmark cannot retrieve its own answer key.

## MCP

The server is stdio-only and loads the index lazily on the first tool call. Register it with the venv interpreter:

```json
{
  "mcpServers": {
    "wsrag": {
      "command": "C:\\path\\to\\wsrag\\.venv\\Scripts\\python.exe",
      "args": ["-m", "wsrag.mcp_server"],
      "env": { "RAG_CONFIG": "C:\\Users\\you\\rag-state\\config.yaml" }
    }
  }
}
```

Tools: `rag_search`, `rag_list_documents`, `rag_get_document`, `rag_stats`.

## Scheduled sync (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-task.ps1
powershell -ExecutionPolicy Bypass -File scripts\remove-task.ps1
```

The task runs `scripts\sync.cmd` every 15 minutes in a non-interactive background session, without opening a console window. It uses S4U logon for the installing account, so it can run while that account is logged out and does not store its password. An idle cycle walks and hashes the corpus without embedding anything; a cycle with changes embeds only those documents and rebuilds the full-text index. Expect up to 15 minutes of lag between saving a file and finding it through search. A `sync.lock` in the index directory prevents concurrent runs, and the task ignores a new start while one is running; a stale lock whose PID is gone is removed automatically. Document rows are merged every 200 files, so an interrupted sync resumes instead of restarting.

The `.cmd` scripts use `RAG_CONFIG` when it is set and `%USERPROFILE%\rag-state\config.yaml` otherwise.

## State

- `index/` — LanceDB `chunks`, `documents`, and `meta` tables plus the full-text index.
- `models/` — FastEmbed model cache.
- `logs/` — `dryrun-*.json`, `parse-*.json`, `sync-*.json`, `eval-*.json`.

The index is a derived artifact. Delete it and run `wsrag sync --rebuild` to reconstruct it. Change the embedding model only with a rebuild; the meta table records the model and dimension, and the server refuses a mismatch.
