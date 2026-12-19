"""PDF file -> Book: PyMuPDF's layout model for the text, the outline for chapters.

The layout model labels every region of a page (body text, heading, page
header, footnote, ...). Regions are kept or dropped by that label, never by
matching their text, and the pages become one ``SpineDoc``. Outline entries
point at pages; an entry starts at the page's next unclaimed heading, and
``chapters.split_at_anchors`` cuts the doc there.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

import pymupdf
from pymupdf4llm.helpers import document_layout

from epub_to_m4b.book import Book, Paragraph, ParagraphKind, file_sha256
from epub_to_m4b.epub.chapters import (
    DEFAULT_MIN_CHARS,
    DEFAULT_TOC_DEPTH,
    SpineDoc,
    TocEntry,
    build_chapters,
)
from epub_to_m4b.errors import EpubToM4bError
from epub_to_m4b.text.split import ends_sentence

# Layout classes read aloud, by the paragraph kind they become. Every other
# class the model assigns (page-header, page-footer, footnote, caption,
# picture, formula) is page furniture or not prose, so it is dropped.
_HEADING_CLASSES = frozenset({"title", "section-header"})
_BODY_CLASSES = frozenset({"text", "list-item"})
_TABLE_CLASS = "table"
# PyMuPDF span flag for superscript text: note markers, never read aloud.
_SUPERSCRIPT_FLAG = 1
# Id and href of the single spine doc the PDF becomes.
_DOC_HREF = "pdf"
# Resolution page 1 is rendered at for the cover image.
COVER_DPI = 150


def read_book(
    path: Path, *, toc_depth: int = DEFAULT_TOC_DEPTH, min_chars: int = DEFAULT_MIN_CHARS
) -> Book:
    with _open(path) as doc:
        layout = document_layout.parse_document(doc, use_ocr=document_layout.OCRMode.NEVER)
        pages = [[p for box in page.boxes for p in _box_paragraphs(box)] for page in layout.pages]
        _join_across_pages(pages)
        spine, toc = _spine_and_toc(pages, doc.get_toc())
        title = _meta(doc, "title") or path.stem
        chapters = build_chapters(spine, toc, title, toc_depth=toc_depth, min_chars=min_chars)
        cover = doc[0].get_pixmap(dpi=COVER_DPI).tobytes("jpeg") if doc.page_count else None
        return Book(
            title=title,
            author=_meta(doc, "author"),
            cover=cover,
            cover_mime="image/jpeg" if cover else None,
            chapters=tuple(chapters),
            source_sha256=file_sha256(path),
        )


def _open(path: Path) -> pymupdf.Document:
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        doc = pymupdf.open(path)
    except RuntimeError as exc:  # pymupdf.FileDataError and friends
        raise EpubToM4bError(f"not a readable PDF: {exc}") from exc

    if not doc.is_pdf:
        doc.close()
        raise EpubToM4bError("not a PDF")

    if doc.needs_pass:
        doc.close()
        raise EpubToM4bError("PDF is password-protected")

    return doc


def _meta(doc: pymupdf.Document, key: str) -> str | None:
    value = " ".join(str((doc.metadata or {}).get(key) or "").split())
    return value or None


def _box_paragraphs(box: Any) -> list[Paragraph]:
    """The paragraphs one layout region contributes; ``[]`` for dropped classes."""
    if box.boxclass == _TABLE_CLASS:
        rows = (box.table or {}).get("extract") or []
        cells = ([" ".join(str(c).split()) for c in row if c] for row in rows)
        return [
            Paragraph(", ".join(t for t in r if t), ParagraphKind.TABLE_ROW)
            for r in cells
            if any(r)
        ]

    if box.boxclass in _HEADING_CLASSES:
        kind = ParagraphKind.HEADING
    elif box.boxclass in _BODY_CLASSES:
        kind = ParagraphKind.BODY
    else:
        return []

    spans = [
        span
        for line in box.textlines or ()
        for span in line["spans"]
        if not span["flags"] & _SUPERSCRIPT_FLAG
    ]
    # get_plain_text joins the spans and undoes line-end hyphenation.
    text = " ".join(document_layout.get_plain_text(spans).split())
    return [Paragraph(text, kind)] if text else []


def _join_across_pages(pages: list[list[Paragraph]]) -> None:
    """Rejoin a paragraph a page break cut in two: the page's last body paragraph
    stops mid-sentence and the next page opens with body text."""
    for page, following in pairwise(pages):
        if not page or not following:
            continue
        last, first = page[-1], following[0]
        if (
            last.kind is ParagraphKind.BODY
            and first.kind is ParagraphKind.BODY
            and not ends_sentence(last.text)
        ):
            page[-1] = Paragraph(f"{last.text} {first.text}", ParagraphKind.BODY)
            del following[0]


def _spine_and_toc(
    pages: Sequence[list[Paragraph]], outline: Sequence[Sequence[Any]]
) -> tuple[list[SpineDoc], list[TocEntry]]:
    """The whole PDF as one ``SpineDoc``, and one ``TocEntry`` per outline entry.

    ``build_chapters`` trusts a TOC by the share of spine docs it starts, so a
    doc per page would make a long book's outline look sparse. One doc with an
    anchor per entry instead lets ``split_at_anchors`` cut it at every entry.

    Outline entries carry only a page number, so the entries targeting a page
    claim its headings in order: the k-th entry for page n starts at that
    page's k-th heading (anchor ``p<n>h<k>``). An entry left without a heading
    starts at the page top (anchor ``p<n>``); one pointing outside the
    document is skipped.
    """
    offsets = [0, *accumulate(len(paras) for paras in pages)]
    headings = [
        [offsets[n] + i for i, p in enumerate(paras) if p.kind is ParagraphKind.HEADING]
        for n, paras in enumerate(pages)
    ]
    claimed = [0] * len(pages)
    anchors: dict[str, int] = {}
    entries: list[TocEntry] = []
    for level, title, page_number, *_ in outline:
        index = page_number - 1
        if not 0 <= index < len(pages):
            continue
        anchor = f"p{page_number}"
        if claimed[index] < len(headings[index]):
            anchors[f"{anchor}h{claimed[index]}"] = headings[index][claimed[index]]
            anchor = f"{anchor}h{claimed[index]}"
            claimed[index] += 1
        else:
            anchors[anchor] = offsets[index]
        entries.append(TocEntry(" ".join(str(title).split()), f"{_DOC_HREF}#{anchor}", int(level)))
    paragraphs = [p for paras in pages for p in paras]
    return [SpineDoc(_DOC_HREF, _DOC_HREF, paragraphs, frozenset(), anchors)], entries
