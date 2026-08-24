"""
Structure-aware chunking: splits on paragraph boundaries first, then packs
paragraphs into chunks up to `chunk_size` tokens, only falling back to a hard
character split for single paragraphs that exceed the limit on their own.
This avoids severing sentences mid-thought the way a blind fixed-size
splitter would, while keeping overlap small and controlled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.ingestion.extractor import Page
from app.utils.tokens import count_tokens


@dataclass
class Chunk:
    text: str
    page_number: int
    chunk_index: int


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0
    buffer = ""
    buffer_page = None

    def flush():
        nonlocal buffer, buffer_page, idx
        if buffer.strip():
            chunks.append(Chunk(text=buffer.strip(), page_number=buffer_page or 1, chunk_index=idx))
            idx += 1
        buffer = ""

    for page in pages:
        for para in _split_paragraphs(page.text):
            if buffer_page is None:
                buffer_page = page.page_number

            candidate = f"{buffer}\n\n{para}".strip() if buffer else para

            if count_tokens(candidate) <= chunk_size:
                buffer = candidate
                continue

            # current buffer is full — flush it, start new buffer with overlap
            if buffer:
                flush()
                overlap_text = _tail_by_tokens(buffer, chunk_overlap) if chunk_overlap else ""
                buffer = f"{overlap_text}\n\n{para}".strip() if overlap_text else para
                buffer_page = page.page_number
            else:
                # single paragraph bigger than chunk_size on its own: hard split
                for piece in _hard_split(para, chunk_size):
                    chunks.append(Chunk(text=piece, page_number=page.page_number, chunk_index=idx))
                    idx += 1
                buffer = ""
                buffer_page = None

    flush()
    return chunks


def _tail_by_tokens(text: str, max_tokens: int) -> str:
    words = text.split()
    tail: list[str] = []
    for w in reversed(words):
        tail.insert(0, w)
        if count_tokens(" ".join(tail)) >= max_tokens:
            break
    return " ".join(tail)


def _hard_split(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    pieces, cur = [], []
    for w in words:
        cur.append(w)
        if count_tokens(" ".join(cur)) >= chunk_size:
            pieces.append(" ".join(cur))
            cur = []
    if cur:
        pieces.append(" ".join(cur))
    return pieces
