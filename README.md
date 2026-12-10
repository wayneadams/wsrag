# wsrag

A local semantic index over your workspace folders, with a stdio MCP search server so coding agents can search prose, notes, and code by meaning. Everything runs on CPU on your own machine. No hosted service, no API key.

It was built for one Windows workstation and runs there every day, indexing a workspace of about 18,600 documents. The configuration is portable. The scheduled-sync scripts are Windows-specific.

## Quality gate

Retrieval changes ship only if they pass a frozen 50-question evaluation: hit@5 ≥ 0.90 and MRR ≥ 0.85. Each question names the file that should come back, or a list of files that each answer it, and a phrase that must appear in the retrieved text.

| Benchmark | Corpus | hit@1 | hit@5 | MRR | phrase@5 | Gate |
|---|---|---|---|---|---|---|
| Private: the author's workspace (gate set), 2026-12-09 | 19,300 documents, 191,712 chunks | 0.780 | 0.980 | 0.856 | 0.760 | pass |
| Public held-out: `eval/heldout.yaml`, scored once after tuning | 767 Python PEP files, 7,913 chunks | 0.540 | 0.860 | 0.658 | 0.760 | fail |
| Public development: `eval/questions.yaml`, after tuning and relabelling | same | 0.740 | 0.960 | 0.809 | 0.740 | fail |
| Public development: `eval/questions.yaml`, first untuned run | same | 0.520 | 0.900 | 0.659 | 0.720 | fail |

The retrieval parameters were tuned against the private set, which passes the gate. The first public set was then scored without retuning and missed the MRR bar. Its misses were examined, which made it a development set, so a second set of 50 questions over 50 other PEPs was written before any tuning and scored once at the end.

**The tuning did not transfer.** The held-out MRR of 0.658 matches the untuned development score, so the development gain came from the relabelling and from fitting the development questions, not from a better retriever. The PEP benchmark still fails the gate on both sets.

What was tried on the development set, one change at a time:

- **Fusion prior: kept, in `eval/config.peps.yaml` only.** On the PEPs the cross-encoder ranks worse than the fused dense and full-text order: MRR 0.659 against 0.715 for fusion order alone. PEP chunks average 584 tokens and `bge-reranker-base` truncates at 512, so it often scores a cut-off chunk. Raising `rrf_prior` from 1 to 32 moved PEP 257, 518, 621, and 678 into the top five, on a plateau from 24 to 64. The private config keeps 1.0.
- **Rerank pool size: no change.** Pools from 20 to 200 moved one or two questions in each direction. Per-leg fusion weights and RRF k behaved the same way.
- **Identifier-aware full-text matching: not built.** The full-text index splits `add_note` into `add` and `note`, which already finds PEP 678, while `[project]` becomes `project` and `except*` becomes `except`. Those identifiers are lost, but no question names them: the misses are paraphrases such as "attach extra context text to an exception", so tokenization cannot reach them.
- **Document title before each chunk when embedding: rejected.** Every PEP has a title, and its chunks otherwise carry no heading, because the reader only recognises `#` headings. With the title prepended, dev MRR at prior 32 fell from 0.820 to 0.794 on the 49 questions both runs shared, and the real misses kept their ranks.
- **Relabelling.** Four development questions had more than one fair answer. Three now accept the companion PEP, and one was reworded; the header of `eval/questions.yaml` records each change.

Reproduce the public result:

```powershell
git clone https://github.com/python/peps eval\corpus\peps
git -C eval\corpus\peps checkout 8cc5cd3069e7ee7c709a993379d3b46e941f830a
uv sync
uv run wsrag sync --config eval\config.peps.yaml
uv run wsrag eval --config eval\config.peps.yaml
uv run wsrag eval --config eval\config.peps.yaml --questions eval\heldout.yaml
```

The PEP build embeds with eight worker processes of eight threads each (`embedding.workers` and `embedding.worker_threads`). On a 64-core machine one ONNX session scales poorly past eight threads: one 64-thread session embeds about 4.4 chunks per second, and eight workers about 9.6, so the PEP index builds in about 16 minutes instead of about 28. The default of one worker keeps the single-session path.

## Retrieval

Each search runs a dense leg and a full-text leg, fuses them with reciprocal-rank fusion (k = 60), reranks the top 50 with a cross-encoder, and returns one chunk per document. Scores combine the reranker, a filename-token prior (3.0), an RRF prior (1.0; 32 in the PEP config), and no heading prior. Results are trimmed to an 18 KB payload budget so they fit in an agent's context.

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
