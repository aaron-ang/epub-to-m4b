from __future__ import annotations

from pathlib import Path

import pytest

from e2audiobook import read
from e2audiobook.book import Book
from e2audiobook.errors import E2AudiobookError


def test_epub_reads_with_epub_reader(tiny_epub: Path) -> None:
    assert read.read_book(tiny_epub).title == "Tiny Book"


def test_suffix_match_ignores_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[Path, int, int]] = []

    def fake(path: Path, *, toc_depth: int, min_chars: int) -> Book:
        calls.append((path, toc_depth, min_chars))
        raise E2AudiobookError("stop")

    monkeypatch.setitem(read._READERS, ".pdf", fake)
    with pytest.raises(E2AudiobookError, match="stop"):
        read.read_book(tmp_path / "BOOK.PDF", toc_depth=2, min_chars=5)
    assert calls == [(tmp_path / "BOOK.PDF", 2, 5)]


def test_unsupported_format_raises(tmp_path: Path) -> None:
    with pytest.raises(E2AudiobookError, match=r"unsupported format '\.txt'"):
        read.read_book(tmp_path / "book.txt")
