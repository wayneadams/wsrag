from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .config import ConfigError, load_config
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wsrag", description="Local workspace retrieval index")
    parser.add_argument("--version", action="version", version=f"wsrag {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    sync_parser = sub.add_parser("sync", help="scan the roots; embedding is not implemented yet")
    sync_parser.add_argument("--dry-run", action="store_true", help="scan and report without parsing or embedding")
    sync_parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    sync_parser.add_argument("--show-pruned", action="store_true", help="print every pruned directory")
    sync_parser.add_argument("--show-paths", type=int, default=0, metavar="N", help="print the first N admitted paths per root")
    sync_parser.add_argument("--root", action="append", default=None, metavar="NAME", help="limit to one root name; repeatable")
    sync_parser.add_argument("--config", default=None, help="path to config.yaml")

    config_parser = sub.add_parser("config", help="show the resolved configuration")
    config_parser.add_argument("--config", default=None, help="path to config.yaml")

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

    if not args.dry_run:
        print(
            "embedding and indexing are not implemented yet. Run with --dry-run "
            "to audit the candidate set.",
            file=sys.stderr,
        )
        return 2

    result = scan(config, args.root)
    summary = result.summary()
    log_path = _write_log(result, config.storage.logs)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print_result(result, args.show_pruned, args.show_paths)
        print(f"log             {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
