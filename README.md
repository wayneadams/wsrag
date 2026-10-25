# wsrag

A local semantic index over `C:\Users\Administrator\workspace` and the NinjaTrader `Custom` tree, with an MCP search server to come.

This is a machine-local tool. It is not packaged for distribution.

## Layout

- Code: `C:\Users\Administrator\workspace\rag-src`
- State: `C:\Users\Administrator\rag-state` (`config.yaml`, `index/`, `models/`, `logs/`)

## Current state

Implemented: configuration, discovery, exclusion matching, format classification, and the dry-run audit. Not implemented: parsing, chunking, embedding, the index, sync transitions, search, and the MCP server.

## Commands

```powershell
uv sync
uv run wsrag config
uv run wsrag sync --dry-run
uv run wsrag sync --dry-run --json
uv run wsrag sync --dry-run --show-pruned --show-paths 5
uv run pytest
```

The dry run writes a JSON summary to `rag-state\logs\dryrun-YYYYMMDD-HHMMSS.json`. It never parses file contents, loads a model, or writes to the index.

## Configuration

The live config is `C:\Users\Administrator\rag-state\config.yaml`. `config.example.yaml` in this repo is the template. `RAG_CONFIG` or `--config` can point elsewhere.

Roots, per-root excludes, universal excludes, include flags, chunking, embedding, rerank, and search settings live in that YAML file. The exclusion list is based on the corpus inventory; every change to it should be followed by a dry run.
