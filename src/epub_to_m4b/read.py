"""Book file -> Book, by format."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from epub_to_m4b.book import Book
from epub_to_m4b.epub import reader as epub_reader
from epub_to_m4b.epub.chapters import DEFAULT_MIN_CHARS, DEFAULT_TOC_DEPTH
from epub_to_m4b.errors import EpubToM4bError
from epub_to_m4b.pdf import reader as pdf_reader


class BookReader(Protocol):
    """A format's reader: book file in, ``Book`` out."""

    def __call__(self, path: Path, *, toc_depth: int, min_chars: int) -> Book: ...


_READERS: dict[str, BookReader] = {
    ".epub": epub_reader.read_book,
    ".pdf": pdf_reader.read_book,
}


def read_book(
    path: Path, *, toc_depth: int = DEFAULT_TOC_DEPTH, min_chars: int = DEFAULT_MIN_CHARS
) -> Book:
    """Read ``path`` with the reader for its extension."""
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise EpubToM4bError(f"unsupported format {path.suffix!r} (expected .epub or .pdf)")

    return reader(path, toc_depth=toc_depth, min_chars=min_chars)
