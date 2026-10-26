from __future__ import annotations

import functools
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .config import Config
from .detect import category_for, is_secret_name, looks_binary, raw_category

FILE_ATTRIBUTE_REPARSE_POINT = 0x400
TEXT_CATEGORIES = {"markdown", "html", "notebooks", "source"}
APPROX_CHARS_PER_TOKEN = 4
DEFAULT_CHUNK_TOKENS = 448


@functools.cache
def compile_glob(pattern: str) -> re.Pattern[str]:
    pattern = pattern.replace("\\", "/").strip("/")
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


def rule_for(rel: str, patterns: tuple[str, ...]) -> str | None:
    for pattern in patterns:
        rx = compile_glob(pattern)
        if rx.match(rel) or rx.match(rel + "/"):
            return pattern
    return None


@dataclass(frozen=True)
class FileHit:
    root: str
    path: str
    rel: str
    category: str
    size: int


@dataclass
class RootResult:
    name: str
    path: str
    admitted: list[FileHit] = field(default_factory=list)
    by_category: Counter = field(default_factory=Counter)
    bytes_by_category: Counter = field(default_factory=Counter)
    by_project: Counter = field(default_factory=Counter)
    bytes_by_project: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    rule_hits: Counter = field(default_factory=Counter)
    pruned: list[dict[str, str]] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    visited_files: int = 0
    visited_dirs: int = 0

    @property
    def bytes(self) -> int:
        return sum(self.bytes_by_category.values())


@dataclass
class ScanResult:
    roots: list[RootResult]
    generated_at: str

    def summary(self) -> dict:
        roots = []
        total_files = total_bytes = text_bytes = 0
        for r in self.roots:
            r_text = sum(v for k, v in r.bytes_by_category.items() if k in TEXT_CATEGORIES)
            text_bytes += r_text
            total_files += len(r.admitted)
            total_bytes += r.bytes
            roots.append({
                "name": r.name,
                "path": r.path,
                "admitted": len(r.admitted),
                "bytes": r.bytes,
                "by_category": dict(r.by_category),
                "bytes_by_category": dict(r.bytes_by_category),
                "by_project": dict(r.by_project),
                "bytes_by_project": dict(r.bytes_by_project),
                "skipped": dict(r.skipped),
                "rule_hits": dict(r.rule_hits),
                "pruned_dirs": len(r.pruned),
                "unreadable": r.unreadable,
                "visited_files": r.visited_files,
                "visited_dirs": r.visited_dirs,
            })
        return {
            "generated_at": self.generated_at,
            "roots": roots,
            "totals": {
                "admitted": total_files,
                "bytes": total_bytes,
                "text_bytes": text_bytes,
                "estimated_chunks": math.ceil(text_bytes / APPROX_CHARS_PER_TOKEN / DEFAULT_CHUNK_TOKENS),
            },
        }


def scan(config: Config, root_names: list[str] | None = None) -> ScanResult:
    selected = set(root_names) if root_names else None
    results: list[RootResult] = []
    for root in config.roots:
        if selected is not None and root.name not in selected:
            continue
        patterns = tuple(config.scan.universal_excludes) + tuple(config.scan.excludes.get(root.name, ()))
        rr = RootResult(name=root.name, path=str(root.path))
        stack: list[tuple[str, str]] = [(str(root.path), "")]
        while stack:
            full, rel = stack.pop()
            try:
                entries = sorted(os.scandir(full), key=lambda e: e.name.lower())
            except OSError as exc:
                rr.unreadable.append(f"{rel or '.'}: {exc}")
                continue
            for entry in entries:
                erel = f"{rel}/{entry.name}" if rel else entry.name
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    rr.skipped["unreadable"] += 1
                    continue
                reparse = entry.is_symlink() or bool(
                    getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT
                )
                if entry.is_dir(follow_symlinks=False):
                    rr.visited_dirs += 1
                    if reparse:
                        rr.skipped["reparse"] += 1
                        rr.pruned.append({"rel": erel, "reason": "reparse"})
                        continue
                    if entry.name.startswith(".") and entry.name not in config.scan.keep_dotdirs:
                        rr.skipped["dotdir"] += 1
                        rr.pruned.append({"rel": erel, "reason": "dotdir"})
                        continue
                    rule = rule_for(erel, patterns)
                    if rule is not None:
                        rr.skipped["rule"] += 1
                        rr.rule_hits[rule] += 1
                        rr.pruned.append({"rel": erel, "reason": rule})
                        continue
                    stack.append((entry.path, erel))
                    continue

                rr.visited_files += 1
                if reparse:
                    rr.skipped["reparse"] += 1
                    continue
                rule = rule_for(erel, patterns)
                if rule is not None:
                    rr.skipped["rule"] += 1
                    rr.rule_hits[rule] += 1
                    rr.pruned.append({"rel": erel, "reason": rule})
                    continue
                if is_secret_name(entry.name) and not config.include.secrets:
                    rr.skipped["secret"] += 1
                    continue
                category = category_for(entry.name, config.include)
                if category is None:
                    if raw_category(entry.name) is None:
                        rr.skipped["extension"] += 1
                    else:
                        rr.skipped["disabled"] += 1
                    continue
                if st.st_size > config.scan.max_file_mb * 1024 * 1024:
                    rr.skipped["oversize"] += 1
                    continue
                if category in TEXT_CATEGORIES and looks_binary(Path(entry.path)):
                    rr.skipped["binary"] += 1
                    continue
                rr.admitted.append(FileHit(root.name, entry.path, erel, category, st.st_size))
                rr.by_category[category] += 1
                rr.bytes_by_category[category] += st.st_size
                project = erel.split("/")[0]
                rr.by_project[project] += 1
                rr.bytes_by_project[project] += st.st_size
        results.append(rr)
    return ScanResult(roots=results, generated_at=datetime.now(UTC).isoformat())
