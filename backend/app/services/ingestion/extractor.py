"""Extracts text page-by-page (PDF) or as a single block (TXT/DOCX), so
downstream chunking can retain page numbers for citations."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Page:
    page_number: int
    text: str


class ExtractionError(Exception):
    pass


def extract_pdf(path: str) -> list[Page]:
    import fitz  # PyMuPDF

    pages: list[Page] = []
    try:
        with fitz.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append(Page(page_number=i, text=text))
    except Exception as e:
        raise ExtractionError(f"Failed to extract PDF: {e}") from e
    return pages


def extract_docx(path: str) -> list[Page]:
    import docx

    try:
        doc = docx.Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        raise ExtractionError(f"Failed to extract DOCX: {e}") from e
    return [Page(page_number=1, text=text)] if text.strip() else []


def extract_txt(path: str) -> list[Page]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except Exception as e:
        raise ExtractionError(f"Failed to read TXT: {e}") from e
    return [Page(page_number=1, text=text)] if text.strip() else []


def extract(path: str, file_type: str) -> list[Page]:
    file_type = file_type.lower().lstrip(".")
    if file_type == "pdf":
        return extract_pdf(path)
    if file_type == "docx":
        return extract_docx(path)
    if file_type == "txt":
        return extract_txt(path)
    raise ExtractionError(f"Unsupported file type: {file_type}")
