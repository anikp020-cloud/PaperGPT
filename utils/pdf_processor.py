"""
PDF extraction + page-aware chunking.

Design rule (LOCKED): the page number for every chunk comes from the PyMuPDF
extraction step and is attached BEFORE chunking. We never infer a page number
after the fact. We do this by extracting each page independently, then chunking
each page's text on its own, so a chunk can never straddle two pages and its
page_number is always exact.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS


class PDFProcessingError(RuntimeError):
    """Raised on any failure to open or extract a PDF. Surfaced to the UI."""


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


def make_paper_id(filename: str, raw_bytes: bytes) -> str:
    """Stable per-document id: filename + content hash.

    Content-hashing means re-uploading the identical file maps to the same
    paper_id (so we can skip re-embedding), while a different file with the
    same name still gets a distinct id.
    """
    digest = hashlib.sha1(raw_bytes).hexdigest()[:12]
    stem = Path(filename).stem
    return f"{stem}-{digest}"


_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
# Rough chars-per-token ratio, used only for the offline fallback below.
_CHARS_PER_TOKEN = 4


def _build_splitter() -> RecursiveCharacterTextSplitter:
    """Token-aware recursive splitter (paragraph-first).

    Primary path: `from_tiktoken_encoder` makes chunk_size/overlap count TOKENS
    via tiktoken, satisfying the 1000/150 *token* spec. Separators are
    paragraph-first ("\\n\\n") before falling back to lines, sentences, spaces,
    and characters.

    Fallback: tiktoken lazily downloads its BPE vocab on first use. In a fully
    offline/locked-down environment that download fails; rather than crash, we
    fall back to a character-length splitter sized at ~4 chars/token. This keeps
    the app usable offline at the cost of slightly less precise token counts.
    """
    try:
        return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=CHUNK_SIZE_TOKENS,
            chunk_overlap=CHUNK_OVERLAP_TOKENS,
            separators=_SEPARATORS,
        )
    except Exception:  # noqa: BLE001 - offline tiktoken vocab fetch, etc.
        return RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE_TOKENS * _CHARS_PER_TOKEN,
            chunk_overlap=CHUNK_OVERLAP_TOKENS * _CHARS_PER_TOKEN,
            separators=_SEPARATORS,
        )


def extract_pages(pdf_bytes: bytes, filename: str) -> list[tuple[int, str]]:
    """Return [(page_number, page_text), ...] with 1-based page numbers.

    Raises PDFProcessingError loudly if the file can't be opened or contains
    zero extractable text (e.g. a scanned image-only PDF with no OCR layer).
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - want to surface any fitz failure
        raise PDFProcessingError(f"Could not open '{filename}': {exc}") from exc

    pages: list[tuple[int, str]] = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append((i + 1, text))  # 1-based page numbers
    finally:
        doc.close()

    if not pages:
        raise PDFProcessingError(
            f"No extractable text found in '{filename}'. It may be a scanned "
            "image-only PDF (OCR is out of scope for this build)."
        )
    return pages


def process_pdf(pdf_bytes: bytes, filename: str) -> tuple[str, list[Chunk]]:
    """Full pipeline for one PDF: extract per page, then chunk per page.

    Returns (paper_id, chunks). Each chunk carries:
        paper_id, paper_filename, page_number, chunk_index
    chunk_index is monotonically increasing across the whole document so it
    doubles as a stable ordering key.
    """
    paper_id = make_paper_id(filename, pdf_bytes)
    pages = extract_pages(pdf_bytes, filename)
    splitter = _build_splitter()

    chunks: list[Chunk] = []
    chunk_index = 0
    for page_number, page_text in pages:
        for piece in splitter.split_text(page_text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    metadata={
                        "paper_id": paper_id,
                        "paper_filename": filename,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1

    if not chunks:
        raise PDFProcessingError(f"'{filename}' produced no chunks after splitting.")
    return paper_id, chunks


if __name__ == "__main__":
    # Tiny self-test used during step 2. Usage:
    #   python -m utils.pdf_processor path/to/sample.pdf
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m utils.pdf_processor <sample.pdf>")
        raise SystemExit(1)

    path = Path(sys.argv[1])
    pid, cs = process_pdf(path.read_bytes(), path.name)
    print(f"paper_id      : {pid}")
    print(f"total chunks  : {len(cs)}")
    pages_seen = sorted({c.metadata['page_number'] for c in cs})
    print(f"pages covered : {pages_seen[0]}..{pages_seen[-1]} ({len(pages_seen)} pages)")
    print("\nfirst 3 chunks (page / index / preview):")
    for c in cs[:3]:
        preview = c.text[:70].replace("\n", " ")
        print(f"  p{c.metadata['page_number']:<3} #{c.metadata['chunk_index']:<3} {preview!r}")
    print("\nlast chunk:")
    last = cs[-1]
    print(f"  p{last.metadata['page_number']} #{last.metadata['chunk_index']} "
          f"{last.text[:70]!r}")
