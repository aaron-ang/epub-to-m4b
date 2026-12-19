"""PDF file -> Book: PyMuPDF's layout model for the text, the outline for chapters.

The layout model labels every region of a page (body text, heading, page
header, footnote, ...). Regions are kept or dropped by that label, never by
matching their text, and the pages become one ``SpineDoc``. Outline entries
point at pages; an entry starts at the page's next unclaimed heading, and
``chapters.split_at_anchors`` cuts the doc there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

import pymupdf
from pymupdf4llm.helpers import document_layout

from e2audiobook.book import Book, Paragraph, ParagraphKind, file_sha256
from e2audiobook.chapters import (
    DEFAULT_MIN_CHARS,
    DEFAULT_TOC_DEPTH,
    MIN_HEADING_KEY_CHARS,
    SpineDoc,
    TocEntry,
    build_chapters,
    heading_key,
)
from e2audiobook.errors import E2AudiobookError
from e2audiobook.text.split import ends_sentence

# Layout classes read aloud, by the paragraph kind they become. Every other
# class the model assigns (page-header, page-footer, footnote, caption,
# picture, formula) is page furniture or not prose, so it is dropped.
_HEADING_CLASSES = frozenset({"title", "section-header"})
_TEXT_CLASS = "text"
_BODY_CLASSES = frozenset({_TEXT_CLASS, "list-item"})
_TABLE_CLASS = "table"
# Largest size, as a fraction of the main text size, a mislabelled footnote
# is set in. Set just under the main size, so only span-size rounding noise
# counts as main text and any deliberately smaller setting is a footnote.
_FOOTNOTE_MAX_SIZE_RATIO = 0.98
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
        try:
            layout = document_layout.parse_document(doc, use_ocr=document_layout.OCRMode.NEVER)
        except (RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:  # a damaged page
            raise E2AudiobookError(f"not a readable PDF: {exc}") from exc

        body_size = _main_size(
            b for page in layout.pages for b in page.boxes if b.boxclass == _TEXT_CLASS
        )
        pages = [
            [p for box in page.boxes for p in _box_paragraphs(box, body_size=body_size)]
            for page in layout.pages
        ]
        _join_across_pages(pages)
        spine, toc = _spine_and_toc(pages, doc.get_toc())
        title = _meta(doc, "title") or path.stem
        chapters = build_chapters(spine, toc, title, toc_depth=toc_depth, min_chars=min_chars)
        return Book(
            title=title,
            author=_meta(doc, "author"),
            cover=doc[0].get_pixmap(dpi=COVER_DPI).tobytes("jpeg"),
            cover_mime="image/jpeg",
            chapters=tuple(chapters),
            source_sha256=file_sha256(path),
        )


def _open(path: Path) -> pymupdf.Document:
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        doc = pymupdf.open(path)
    except RuntimeError as exc:  # pymupdf.FileDataError and friends
        raise E2AudiobookError(f"not a readable PDF: {exc}") from exc

    if not doc.is_pdf:
        doc.close()
        raise E2AudiobookError("not a PDF")

    if doc.needs_pass:
        doc.close()
        raise E2AudiobookError("PDF is password-protected")

    if not doc.page_count:
        doc.close()
        raise E2AudiobookError("PDF has no pages")

    return doc


def _meta(doc: pymupdf.Document, key: str) -> str | None:
    value = " ".join(str((doc.metadata or {}).get(key) or "").split())
    return value or None


def _main_size(boxes: Iterable[Any]) -> float:
    """The font size most characters in ``boxes`` are set in; ``0.0`` if none."""
    chars: Counter[float] = Counter()
    for box in boxes:
        for line in box.textlines or ():
            for span in line["spans"]:
                chars[round(span["size"], 1)] += len(span["text"])
    return max(chars, key=chars.__getitem__) if chars else 0.0


def _box_paragraphs(box: Any, *, body_size: float) -> list[Paragraph]:
    """The paragraphs one layout region contributes; ``[]`` for dropped classes.
    ``body_size`` is the book's main text size (``_main_size``)."""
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

    lines = box.textlines or []
    if box.boxclass == _TEXT_CLASS and _is_footnote(box, body_size):
        return []

    spans = [
        span for line in lines for span in line["spans"] if not span["flags"] & _SUPERSCRIPT_FLAG
    ]
    # get_plain_text joins the spans and undoes line-end hyphenation.
    text = " ".join(document_layout.get_plain_text(spans).split())
    return [Paragraph(text, kind)] if text else []


def _is_footnote(box: Any, body_size: float) -> bool:
    """A text region the model mislabelled: it opens on a superscript note marker
    (pymupdf4llm's own renderer checks the same) and is set smaller than the
    main text, unlike a body paragraph that happens to start with a raised
    character. List items are never checked: their bullet glyph is small and
    raised, so it reads as superscript."""
    lines = box.textlines or []
    return (
        bool(lines)
        and document_layout.is_superscripted(lines[0])
        and _main_size([box]) < body_size * _FOOTNOTE_MAX_SIZE_RATIO
    )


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
    claim its headings in order, each the next one its title matches
    (``_matching_heading``): anchor ``p<n>h<k>`` for page n's k-th heading.
    An entry left without a heading starts at the page top (anchor ``p<n>``);
    one pointing outside the document is skipped.
    """
    offsets = [0, *accumulate(len(paras) for paras in pages)]
    headings = [
        [
            (offsets[n] + i, heading_key(p.text))
            for i, p in enumerate(paras)
            if p.kind is ParagraphKind.HEADING
        ]
        for n, paras in enumerate(pages)
    ]
    # Per page, how many of its headings are claimed or passed over.
    used = [0] * len(pages)
    anchors: dict[str, int] = {}
    entries: list[TocEntry] = []
    for level, raw_title, page_number, *_ in outline:
        index = page_number - 1
        if not 0 <= index < len(pages):
            continue
        title = " ".join(str(raw_title).split())
        anchor = f"p{page_number}"
        free = headings[index][used[index] :]
        if free:
            first, last = _matching_headings(title, free)
            anchor = f"{anchor}h{used[index] + first}"
            anchors[anchor] = free[first][0]
            used[index] += last + 1
        else:
            anchors[anchor] = offsets[index]
        entries.append(TocEntry(title, f"{_DOC_HREF}#{anchor}", int(level)))
    paragraphs = [p for paras in pages for p in paras]
    return [SpineDoc(_DOC_HREF, _DOC_HREF, paragraphs, frozenset(), anchors)], entries


def _matching_headings(title: str, free: Sequence[tuple[int, str]]) -> tuple[int, int]:
    """First and last index of the headings an outline entry starts at, among a
    page's unclaimed headings as (paragraph index, ``heading_key``): the
    earliest run of adjacent headings whose joined text the title ends with (a
    title may add a label such as "Chapter"; a chapter number and its name may
    be separate regions), else just the first heading. A heading the outline
    does not list, such as a closing "Notes" section, is so passed over."""
    wanted = heading_key(title)
    for first in range(len(free)):
        joined = ""
        for last in range(first, len(free)):
            if last > first and free[last][0] != free[last - 1][0] + 1:
                break  # body text between: no longer one heading
            joined = f"{joined} {free[last][1]}".strip()
            if joined == wanted or (
                len(joined) >= MIN_HEADING_KEY_CHARS and wanted.endswith(f" {joined}")
            ):
                return first, last
            if len(joined) >= len(wanted):
                break

    return 0, 0
