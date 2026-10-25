from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .config import ConfigError, load_config
from .parse import ParseResult, parse_hits
from .walk import ScanResult, scan

VERSION = "0.1.0"


def _fmt_bytes(value: int) -> str:
    return f"{value / 1048576:.2f} MB"


def print_result(result: ScanResult, show_pruned: bool, show_paths: int) -> None:
    for root in result.roots:
        print(f"{root.name}  {root.path}")
        print(f"  admitted      {len(root.admitted):>9,} files  {_fmt_bytes(root.bytes):>12}")
        print(f"  visited       {root.visited_files:>9,} files  {root.visited_dirs:>8,} dirs")
        skipped = ", ".join(f"{k}={v:,}" for k, v in sorted(root.skipped.items()))
        print(f"  skipped       {skipped or 'none'}")
        categories = ", ".join(f"{k}={v:,}" for k, v in sorted(root.by_category.items()))
        print(f"  categories    {categories or 'none'}")
        if root.bytes_by_project:
            top = sorted(root.bytes_by_project.items(), key=lambda kv: -kv[1])[:10]
            print("  projects      " + ", ".join(f"{k} {v / 1048576:.1f}MB" for k, v in top))
        if show_pruned:
            if root.pruned:
                print("  pruned:")
                for item in root.pruned:
                    print(f"    {item['rel']}  ({item['reason']})")
        elif root.rule_hits:
            top = sorted(root.rule_hits.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            print("  top rules     " + ", ".join(f"{k} x{v}" for k, v in top))
        if root.unreadable:
            print(f"  unreadable    {len(root.unreadable)}")
        for hit in root.admitted[:show_paths]:
            print(f"    {hit.rel}")
        print()

    totals = result.summary()["totals"]
    print(f"total admitted  {totals['admitted']:,} files  {_fmt_bytes(totals['bytes'])}")
    print(
        f"text volume     {_fmt_bytes(totals['text_bytes'])}  "
        f"(~{totals['estimated_chunks']:,} chunks at {448} tokens, bytes/4 estimate)"
    )


def _write_log(result: ScanResult, logs: Path) -> Path:
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = logs / f"dryrun-{stamp}.json"
    path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    return path


def _write_parse_log(result: ParseResult, logs: Path) -> Path:
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = logs / f"parse-{stamp}.json"
    path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    return path


def print_parse(result: ParseResult, show_errors: int) -> None:
    print("parse")
    print(f"  files         {result.files_parsed:>9,} parsed  {result.files_failed:>6,} failed")
    print(f"  chunks        {result.chunks:>9,}")
    print(f"  tokens        {result.tokens:>9,}")
    categories = ", ".join(
        f"{name}={result.chunks_by_category.get(name, 0):,}"
        for name in sorted(result.chunks_by_category)
    )
    print(f"  chunks/cat    {categories or 'none'}")
    if result.chunks_by_project:
        top = sorted(result.chunks_by_project.items(), key=lambda kv: -kv[1])[:10]
        print("  projects      " + ", ".join(f"{k} {v:,}" for k, v in top))
    if result.errors:
        print(f"  errors        {len(result.errors):,}")
        for error in result.errors[:show_errors]:
            print(f"    {error.rel}: {error.error}")


def _write_build_log(result, logs: Path) -> Path:
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = logs / f"build-{stamp}.json"
    path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    return path


def print_build(result) -> None:
    print("build")
    print(f"  files         {result.files:>9,} indexed  {result.files_failed:>6,} failed")
    print(f"  chunks        {result.chunks:>9,}")
    print(f"  tokens        {result.tokens:>9,}")
    rate = result.chunks / result.seconds if result.seconds else 0.0
    print(f"  rate          {rate:>9.2f} chunks/s")
    if result.errors:
        print(f"  errors        {len(result.errors):,}")
        for error in result.errors[:5]:
            print(f"    {error['path']}: {error['error']}")


def print_sync(result) -> None:
    print("sync")
    print(
        f"  files         new={result.new:,} changed={result.changed:,} "
        f"unchanged={result.unchanged:,} renamed={result.renamed:,} deleted={result.deleted:,} "
        f"failed={result.failed:,}"
    )
    print(f"  chunks        +{result.chunks_added:,}  -{result.chunks_deleted:,}")
    rate = result.chunks_added / result.seconds if result.seconds else 0.0
    print(f"  rate          {rate:>9.2f} chunks/s")
    if result.errors:
        print(f"  errors        {len(result.errors):,}")
        for error in result.errors[:5]:
            print(f"    {error['path']}: {error['error']}")


def _write_sync_log(result, logs: Path) -> Path:
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = logs / f"sync-{stamp}.json"
    path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wsrag", description="Local workspace retrieval index")
    parser.add_argument("--version", action="version", version=f"wsrag {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    sync_parser = sub.add_parser("sync", help="scan the roots; embedding is not implemented yet")
    sync_parser.add_argument("--dry-run", action="store_true", help="scan and report without parsing or embedding")
    sync_parser.add_argument("--parse", action="store_true", help="read and chunk every admitted file without embedding")
    sync_parser.add_argument("--rebuild", action="store_true", help="drop the index and rebuild from scratch")
    sync_parser.add_argument("--show-errors", type=int, default=10, metavar="N", help="print the first N parse errors")
    sync_parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    sync_parser.add_argument("--show-pruned", action="store_true", help="print every pruned directory")
    sync_parser.add_argument("--show-paths", type=int, default=0, metavar="N", help="print the first N admitted paths per root")
    sync_parser.add_argument("--root", action="append", default=None, metavar="NAME", help="limit to one root name; repeatable")
    sync_parser.add_argument("--config", default=None, help="path to config.yaml")

    config_parser = sub.add_parser("config", help="show the resolved configuration")
    config_parser.add_argument("--config", default=None, help="path to config.yaml")

    search_parser = sub.add_parser("search", help="query the local index")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=None)
    search_parser.add_argument("--scope", default=None, help="root name, e.g. workspace")
    search_parser.add_argument("--kind", default=None, help="category, e.g. source or markdown")
    search_parser.add_argument("--path-prefix", default=None, help="relative path prefix")
    search_parser.add_argument("--no-rerank", action="store_true")
    search_parser.add_argument("--json", action="store_true")
    search_parser.add_argument("--config", default=None, help="path to config.yaml")

    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.command == "config":
        print(f"config     {config.path}")
        for root in config.roots:
            print(f"root       {root.name}: {root.path}")
        print(f"index      {config.storage.index}")
        print(f"models     {config.storage.models}")
        print(f"logs       {config.storage.logs}")
        print(f"include    {config.include}")
        return 0

    if args.command == "search":
        from .embed import FastEmbedder
        from .search import SearchEngine

        embedder = FastEmbedder(
            model_name=config.embedding.model,
            dim=config.embedding.dim,
            cache_dir=config.storage.models,
            batch=config.embedding.batch,
            threads=config.embedding.threads,
        )
        engine = SearchEngine(config, embedder)
        result = engine.search(
            args.query,
            limit=args.limit,
            scope=args.scope,
            kind=args.kind,
            path_prefix=args.path_prefix,
            rerank=False if args.no_rerank else None,
        )
        if args.json:
            print(json.dumps(result.as_dict(), indent=2))
        else:
            print(
                f"{len(result.matches)} matches in {result.took_ms} ms "
                f"(reranked={result.reranked}, truncated={result.truncated})"
            )
            for match in result.matches:
                location = match.get("rel", "")
                if match.get("heading"):
                    location += f"  [{match['heading']}]"
                if match.get("page"):
                    location += f"  p.{match['page']}"
                if match.get("start_line"):
                    location += f"  L{match['start_line']}"
                print(f"\n{match['score']:.4f}  {location}")
                print(match["text"][:400].replace("\n", " "))
        return 0

    result = scan(config, args.root)
    summary = result.summary()
    log_path = _write_log(result, config.storage.logs)
    hits = [hit for root in result.roots for hit in root.admitted]

    if not args.dry_run and not args.parse:
        from .embed import FastEmbedder
        from .sync import run_sync

        embedder = FastEmbedder(
            model_name=config.embedding.model,
            dim=config.embedding.dim,
            cache_dir=config.storage.models,
            batch=config.embedding.batch,
            threads=config.embedding.threads,
        )
        sync_stats = run_sync(config, hits, embedder, rebuild=args.rebuild)
        sync_log = _write_sync_log(sync_stats, config.storage.logs)
        if args.json:
            print(json.dumps({"scan": summary, "sync": sync_stats.summary()}, indent=2))
        else:
            print_result(result, args.show_pruned, args.show_paths)
            print_sync(sync_stats)
            print(f"log             {log_path}")
            print(f"sync log        {sync_log}")
        return 0

    parse_result = None
    parse_log = None
    if args.parse:
        parse_result = parse_hits(hits, config.chunking)
        parse_log = _write_parse_log(parse_result, config.storage.logs)

    if args.json:
        payload = {"scan": summary}
        if parse_result is not None:
            payload["parse"] = parse_result.summary()
        print(json.dumps(payload, indent=2))
    else:
        print_result(result, args.show_pruned, args.show_paths)
        if parse_result is not None:
            print_parse(parse_result, args.show_errors)
        print(f"log             {log_path}")
        if parse_log is not None:
            print(f"parse log       {parse_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
