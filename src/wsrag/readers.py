from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from docx import Document
from ebooklib import ITEM_DOCUMENT, epub
from pypdf import PdfReader

from .config import Chunking
from .tokens import count_tokens, windows

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
HTML_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
HTML_BLOCKS = ("p", "li", "pre", "blockquote", "td", "th", "figcaption", "dd", "dt")

CODE_START = {
    ".py": re.compile(r"^\s*(?:async\s+def|def|class)\s+\w+"),
    ".cs": re.compile(
        r"^\s*(?:(?:public|private|protected|internal|static|sealed|partial|abstract|async|"
        r"override|virtual|extern|new|unsafe|readonly)\b.*\b(?:class|struct|interface|enum|"
        r"record|delegate)\b|(?:public|private|protected|internal|static|async|override|"
        r"virtual|sealed|unsafe|extern|new)\b[^;=]*\([^;]*\)\s*$|namespace\b)"
    ),
    ".js": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type|enum)\b"),
    ".ts": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type|enum)\b"),
    ".tsx": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type|enum)\b"),
    ".jsx": re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var|interface|type|enum)\b"),
    ".go": re.compile(r"^(?:func|type)\s+"),
    ".rs": re.compile(r"^\s*(?:pub\s+)?(?:fn|struct|enum|impl|trait|mod)\b"),
    ".java": re.compile(r"^\s*(?:public|private|protected|static|final|abstract|sealed)?\s*(?:class|interface|enum|record|void|[\w<>\[\]]+)\s+\w+\s*\("),
    ".kt": re.compile(r"^\s*(?:public|private|protected|internal|sealed|data|abstract)?\s*(?:class|interface|object|fun|val|var)\b"),
}


@dataclass
class Block:
    text: str
    heading: str = ""
    cell_index: int | None = None
    cell_type: str | None = None
    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol: str = ""


@dataclass
class Chunk:
    text: str
    heading: str = ""
    cell_index: int | None = None
    cell_type: str | None = None
    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol: str = ""
    token_count: int = 0


class UnsupportedFormat(RuntimeError):
    pass


def _heading_path(paths: list[str]) -> str:
    return " > ".join(p for p in paths if p)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")


def _markdown_blocks(text: str) -> list[Block]:
    lines = text.splitlines()
    start_index = 0
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                start_index = i + 1
                break

    paths = [""] * 6
    blocks: list[Block] = []
    buf: list[str] = []
    start: int | None = None
    heading = ""

    def flush(end_line: int) -> None:
        nonlocal buf, start
        body = "\n".join(buf).strip()
        if body:
            blocks.append(Block(body, heading, start_line=start, end_line=end_line))
        buf = []
        start = None

    for idx in range(start_index, len(lines)):
        line = lines[idx]
        lineno = idx + 1
        match = HEADING_RE.match(line)
        if match:
            flush(lineno - 1)
            level = len(match.group(1))
            paths[level - 1] = match.group(2).strip()
            for k in range(level, 6):
                paths[k] = ""
            heading = _heading_path(paths)
            buf = [line]
            start = lineno
            continue
        if start is None and line.strip():
            start = lineno
        if start is not None:
            buf.append(line)
    flush(len(lines))
    return blocks


def _html_blocks(text: str) -> list[Block]:
    soup = BeautifulSoup(text, "lxml")
    for bad in soup(["script", "style", "noscript", "template"]):
        bad.decompose()
    root = soup.body or soup
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    paths = [""] * 6
    blocks: list[Block] = []
    buf: list[str] = []
    heading = title

    def flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            blocks.append(Block(body, heading))
        buf = []

    for element in root.find_all(True):
        name = element.name
        if name in HTML_HEADINGS:
            flush()
            level = int(name[1])
            paths[level - 1] = element.get_text(" ", strip=True)
            for k in range(level, 6):
                paths[k] = ""
            heading = _heading_path(paths) or title
            buf = [element.get_text(" ", strip=True)]
            continue
        if name in HTML_BLOCKS:
            if element.find(HTML_BLOCKS):
                continue
            body = element.get_text("\n" if name == "pre" else " ", strip=True)
            if body:
                buf.append(body)
    flush()
    return blocks


def _notebook_blocks(path: Path, include_outputs: bool) -> list[Block]:
    notebook = nbformat.read(path, as_version=4)
    language = ""
    kernelspec = notebook.metadata.get("kernelspec") or {}
    if isinstance(kernelspec, dict):
        language = kernelspec.get("language") or ""
    paths = [""] * 6
    blocks: list[Block] = []
    buf: list[str] = []
    heading = ""
    cell_index: int | None = None

    def flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            blocks.append(Block(body, heading, cell_index=cell_index, cell_type="markdown"))
        buf = []

    for idx, cell in enumerate(notebook.cells):
        source = (cell.source or "").strip()
        if not source:
            continue
        if cell.cell_type == "markdown":
            flush()
            cell_index = idx
            for line in source.splitlines():
                match = HEADING_RE.match(line)
                if match:
                    flush()
                    level = len(match.group(1))
                    paths[level - 1] = match.group(2).strip()
                    for k in range(level, 6):
                        paths[k] = ""
                    heading = _heading_path(paths)
                buf.append(line)
            flush()
        elif cell.cell_type == "code":
            flush()
            cell_index = idx
            body = f"```{language}\n{source}\n```"
            if include_outputs and cell.get("outputs"):
                extras: list[str] = []
                for output in cell["outputs"]:
                    text = output.get("text") if isinstance(output, dict) else None
                    if text:
                        extras.append(text if isinstance(text, str) else "".join(text))
                    data = output.get("data") if isinstance(output, dict) else None
                    if isinstance(data, dict) and "text/plain" in data:
                        value = data["text/plain"]
                        extras.append(value if isinstance(value, str) else "".join(value))
                if extras:
                    body += "\n\nOutput:\n" + "\n".join(e[:2000] for e in extras)
            blocks.append(Block(body, heading, cell_index=idx, cell_type="code"))
    return blocks


def _pdf_blocks(path: Path) -> list[Block]:
    reader = PdfReader(str(path))
    blocks: list[Block] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            blocks.append(Block(text, page=index))
    return blocks


def _docx_blocks(path: Path) -> list[Block]:
    document = Document(str(path))
    paths = [""] * 6
    blocks: list[Block] = []
    buf: list[str] = []
    heading = ""

    def flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if body:
            blocks.append(Block(body, heading))
        buf = []

    for paragraph in document.paragraphs:
        text = (paragraph.text or "").strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style else ""
        match = re.match(r"Heading (\d+)", style)
        if match:
            flush()
            level = min(6, int(match.group(1)))
            paths[level - 1] = text
            for k in range(level, 6):
                paths[k] = ""
            heading = _heading_path(paths)
            buf = [text]
        else:
            buf.append(text)
    flush()
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(Block(" | ".join(cells), heading))
    return blocks


def _epub_blocks(path: Path) -> list[Block]:
    book = epub.read_epub(str(path))
    blocks: list[Block] = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        html = item.get_content().decode("utf-8", errors="replace")
        blocks.extend(_html_blocks(html))
    return blocks


def _code_blocks(text: str, suffix: str) -> list[Block]:
    lines = text.splitlines()
    pattern = CODE_START.get(suffix)
    starts: list[int] = []
    if pattern is not None:
        starts = [i for i, line in enumerate(lines) if pattern.match(line)]
    if not starts:
        blocks: list[Block] = []
        buf: list[str] = []
        start: int | None = None
        for i, line in enumerate(lines):
            if not line.strip():
                if buf:
                    blocks.append(Block("\n".join(buf), start_line=start + 1, end_line=i))
                    buf = []
                    start = None
                continue
            if start is None:
                start = i
            buf.append(line)
        if buf:
            blocks.append(Block("\n".join(buf), start_line=start + 1, end_line=len(lines)))
        return blocks

    blocks = []
    if starts[0] > 0:
        header = "\n".join(lines[: starts[0]]).strip()
        if header:
            blocks.append(Block(header, start_line=1, end_line=starts[0]))
    for pos, begin in enumerate(starts):
        end = starts[pos + 1] if pos + 1 < len(starts) else len(lines)
        body = "\n".join(lines[begin:end]).strip()
        if not body:
            continue
        symbol = next((line.strip() for line in lines[begin:end] if line.strip()), "")
        blocks.append(
            Block(body, start_line=begin + 1, end_line=end, symbol=symbol[:140], heading=symbol[:140])
        )
    return blocks


def _pack_code_blocks(blocks: list[Block], max_tokens: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[Block] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        text = "\n\n".join(block.text for block in current).strip()
        if text:
            first, last = current[0], current[-1]
            for piece in windows(text, max_tokens, overlap):
                body = piece.strip()
                if body:
                    chunks.append(
                        Chunk(
                            text=body,
                            heading=first.heading,
                            start_line=first.start_line,
                            end_line=last.end_line,
                            symbol=first.symbol,
                            token_count=count_tokens(body),
                        )
                    )
        current = []
        current_tokens = 0

    for block in blocks:
        block_tokens = count_tokens(block.text)
        if block.symbol == "" and current:
            flush()
        if block_tokens > max_tokens:
            flush()
            chunks.extend(_emit(block, max_tokens, overlap))
            continue
        if current and current_tokens + block_tokens > max_tokens:
            flush()
        current.append(block)
        current_tokens += block_tokens
        if block.symbol == "":
            flush()
    flush()
    return chunks


def _emit(block: Block, max_tokens: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for piece in windows(block.text, max_tokens, overlap):
        body = piece.strip()
        if not body:
            continue
        chunks.append(
            Chunk(
                text=body,
                heading=block.heading,
                cell_index=block.cell_index,
                cell_type=block.cell_type,
                page=block.page,
                start_line=block.start_line,
                end_line=block.end_line,
                symbol=block.symbol,
                token_count=count_tokens(body),
            )
        )
    return chunks


def read_file(path: Path, category: str, chunking: Chunking) -> list[Chunk]:
    suffix = path.suffix.lower()
    if category == "markdown":
        text = _read_text(path)
        blocks = _markdown_blocks(text) if suffix != ".txt" else [Block(text)] if text.strip() else []
        return [c for b in blocks for c in _emit(b, chunking.tokens, chunking.overlap)]
    if category == "html":
        blocks = _html_blocks(_read_text(path))
        return [c for b in blocks for c in _emit(b, chunking.html_tokens, chunking.overlap)]
    if category == "notebooks":
        blocks = _notebook_blocks(path, chunking.notebook_outputs)
        return [c for b in blocks for c in _emit(b, chunking.notebook_cell_tokens, 64)]
    if category == "pdf":
        blocks = _pdf_blocks(path)
        return [c for b in blocks for c in _emit(b, chunking.tokens, chunking.overlap)]
    if category == "office":
        if suffix == ".docx":
            blocks = _docx_blocks(path)
            return [c for b in blocks for c in _emit(b, chunking.tokens, chunking.overlap)]
        if suffix == ".epub":
            blocks = _epub_blocks(path)
            return [c for b in blocks for c in _emit(b, chunking.html_tokens, chunking.overlap)]
        raise UnsupportedFormat(f"office format not implemented: {suffix}")
    if category == "source":
        blocks = _code_blocks(_read_text(path), suffix)
        return _pack_code_blocks(blocks, chunking.code_tokens, 64)
    raise UnsupportedFormat(f"category not implemented: {category}")
