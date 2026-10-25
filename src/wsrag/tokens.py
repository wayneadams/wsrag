from __future__ import annotations

import functools

import tiktoken

ENCODING_NAME = "o200k_base"


@functools.cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_encoding().encode(text))


def windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    if not text.strip():
        return []
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap < 0 or overlap >= max_tokens:
        raise ValueError("overlap must be >= 0 and < max_tokens")
    enc = _encoding()
    ids = enc.encode(text)
    if len(ids) <= max_tokens:
        return [text]
    step = max_tokens - overlap
    pieces: list[str] = []
    for start in range(0, len(ids), step):
        chunk = ids[start:start + max_tokens]
        if not chunk:
            break
        pieces.append(enc.decode(chunk))
        if start + max_tokens >= len(ids):
            break
    return pieces
