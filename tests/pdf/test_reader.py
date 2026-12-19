from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from pymupdf4llm.helpers.document_layout import LayoutBox

from e2audiobook.book import Paragraph, ParagraphKind
from e2audiobook.chapters import build_chapters
from e2audiobook.errors import E2AudiobookError
from e2audiobook.pdf.reader import (
    _box_paragraphs,
    _join_across_pages,
    _spine_and_toc,
    read_book,
)

H = ParagraphKind.HEADING
B = ParagraphKind.BODY
ROW = ParagraphKind.TABLE_ROW


def _span(text: str, *, flags: int = 0, size: float = 11.0) -> dict[str, object]:
    return {"text": text, "flags": flags, "size": size, "origin": (0.0, 10.0)}


def _box(boxclass: str, *texts: str, superscript: str | None = None) -> LayoutBox:
    spans = [_span(t) for t in texts]
    if superscript:
        spans.append(_span(superscript, flags=1))
    return LayoutBox(0, 0, 1, 1, boxclass, textlines=[{"spans": spans, "bbox": [0, 0, 1, 1]}])


def test_box_classes_map_to_paragraph_kinds() -> None:
    assert _box_paragraphs(_box("section-header", "Chapter 1"), body_size=11.0) == [
        Paragraph("Chapter 1", H)
    ]
    assert _box_paragraphs(_box("title", "A Book"), body_size=11.0) == [Paragraph("A Book", H)]
    assert _box_paragraphs(_box("list-item", "an item"), body_size=11.0) == [
        Paragraph("an item", B)
    ]
    assert _box_paragraphs(_box("text", "impor-", "tant words"), body_size=11.0) == [
        Paragraph("important words", B)
    ]


@pytest.mark.parametrize(
    "boxclass", ["page-header", "page-footer", "footnote", "caption", "picture", "formula"]
)
def test_page_furniture_is_dropped(boxclass: str) -> None:
    assert _box_paragraphs(_box(boxclass, "Downloaded from somewhere"), body_size=11.0) == []


def test_superscript_note_markers_are_dropped() -> None:
    assert _box_paragraphs(_box("text", "A claim.", superscript="1"), body_size=11.0) == [
        Paragraph("A claim.", B)
    ]


def test_small_text_box_opening_on_a_note_marker_is_a_footnote() -> None:
    spans = [_span("1", flags=1, size=6.0), _span("See Smith, p. 12.", size=8.0)]
    line = {"spans": spans, "bbox": [0, 0, 1, 1]}
    assert _box_paragraphs(LayoutBox(0, 0, 1, 1, "text", textlines=[line]), body_size=11.0) == []


def test_body_size_text_box_opening_on_a_note_marker_is_kept() -> None:
    line = {"spans": [_span("3", flags=1), _span("continues the paragraph.")], "bbox": [0, 0, 1, 1]}
    box = LayoutBox(0, 0, 1, 1, "text", textlines=[line])
    assert _box_paragraphs(box, body_size=11.0) == [Paragraph("continues the paragraph.", B)]


def test_text_box_set_a_little_smaller_than_the_body_is_a_footnote() -> None:
    spans = [_span("4", flags=1, size=6.0), _span("A note.", size=9.5)]
    box = LayoutBox(0, 0, 1, 1, "text", textlines=[{"spans": spans, "bbox": [0, 0, 1, 1]}])
    assert _box_paragraphs(box, body_size=10.0) == []


def test_text_box_barely_smaller_than_the_body_is_kept() -> None:
    spans = [_span("3", flags=1, size=6.0), _span("continues.", size=10.9)]
    box = LayoutBox(0, 0, 1, 1, "text", textlines=[{"spans": spans, "bbox": [0, 0, 1, 1]}])
    assert _box_paragraphs(box, body_size=11.0) == [Paragraph("continues.", B)]


def test_list_item_opening_on_a_raised_bullet_is_kept() -> None:
    line = {"spans": [_span("•", flags=1), _span("First point.")], "bbox": [0, 0, 1, 1]}
    box = LayoutBox(0, 0, 1, 1, "list-item", textlines=[line])
    assert _box_paragraphs(box, body_size=11.0) == [Paragraph("First point.", B)]


def test_empty_text_box_gives_nothing() -> None:
    assert _box_paragraphs(_box("text", "  "), body_size=11.0) == []


def test_table_rows_join_their_cells() -> None:
    box = LayoutBox(0, 0, 1, 1, "table", table={"extract": [["a", None, "b  c"], [None, ""]]})
    assert _box_paragraphs(box, body_size=11.0) == [Paragraph("a, b c", ROW)]


def test_paragraph_cut_by_page_break_is_joined() -> None:
    pages = [[Paragraph("It ran on and", B)], [Paragraph("on.", B), Paragraph("Next.", B)]]
    _join_across_pages(pages)
    assert pages == [[Paragraph("It ran on and on.", B)], [Paragraph("Next.", B)]]


def test_finished_sentence_heading_and_empty_page_are_not_joined() -> None:
    pages = [
        [Paragraph("Done.", B)],
        [Paragraph("Fresh start", B)],
        [Paragraph("Heading", H)],
        [],
        [Paragraph("After a blank page", B)],
    ]
    _join_across_pages(pages)
    assert [len(p) for p in pages] == [1, 1, 1, 0, 1]


def test_outline_entries_claim_page_headings_in_order() -> None:
    pages = [
        [Paragraph("Ch 2", H), Paragraph("x", B), Paragraph("2.1", H)],
        [Paragraph("y", B)],
    ]
    outline = [[1, "Chapter  2", 1], [2, "2.1 Sec", 1], [2, "2.2 Sec", 2], [1, "Gone", -1]]
    spine, entries = _spine_and_toc(pages, outline)
    assert [(e.title, e.href, e.depth) for e in entries] == [
        ("Chapter 2", "pdf#p1h0", 1),
        ("2.1 Sec", "pdf#p1h1", 2),
        ("2.2 Sec", "pdf#p2", 2),
    ]
    [doc] = spine
    assert len(doc.paragraphs) == 4
    assert doc.anchors == {"p1h0": 0, "p1h1": 2, "p2": 3}


def test_outline_entry_passes_over_an_unlisted_heading() -> None:
    pages = [
        [
            Paragraph("Further reading", H),
            Paragraph("x", B),
            Paragraph("4 Fundamentals", H),
            Paragraph("y", B),
            Paragraph("4.1 Scope", H),
        ]
    ]
    outline = [[1, "Chapter 4. Fundamentals", 1], [2, "Unmatched section", 1]]
    [doc], entries = _spine_and_toc(pages, outline)
    assert [e.href for e in entries] == ["pdf#p1h1", "pdf#p1h2"]
    assert doc.anchors == {"p1h1": 2, "p1h2": 4}


def test_outline_entry_starts_at_a_number_heading_split_from_its_name() -> None:
    pages = [[Paragraph("x", B), Paragraph("4", H), Paragraph("Fundamentals", H)]]
    [doc], entries = _spine_and_toc(pages, [[1, "Chapter 4. Fundamentals", 1]])
    assert [e.href for e in entries] == ["pdf#p1h0"]
    assert doc.anchors == {"p1h0": 1}


def test_heading_run_stops_at_body_text() -> None:
    pages = [[Paragraph("3", H), Paragraph("x", B), Paragraph("Data", H)]]
    [doc], _ = _spine_and_toc(pages, [[1, "3 Data", 1]])
    assert doc.anchors == {"p1h1": 2}


def test_sparse_outline_over_many_pages_still_sets_chapters() -> None:
    body = "A sentence long enough to count as body text. " * 40
    pages = [[Paragraph(f"Part {n}", H), Paragraph(body, B)] for n in range(1, 11)]
    spine, entries = _spine_and_toc(pages, [[1, "One", 1], [1, "Two", 6]])
    chapters = build_chapters(spine, entries, "Book")
    assert [c.title for c in chapters] == ["One", "Two"]
    assert [len(c.paragraphs) for c in chapters] == [10, 10]


def test_missing_file_raises_oserror(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_book(tmp_path / "nope.pdf")


def test_garbage_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(E2AudiobookError, match="not a readable PDF"):
        read_book(path)


def test_pdf_without_pages_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.write_bytes(
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"
    )
    with pytest.raises(E2AudiobookError, match="no pages"):
        read_book(path)


def test_password_protected_pdf_raises(tmp_path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    path = tmp_path / "locked.pdf"
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(E2AudiobookError, match="password-protected"):
        read_book(path)


_BODY = " ".join(["The narrator reads this sentence aloud to the listener."] * 12)
_FOOTER = "Downloaded from example.org by guest"


def _write_pdf(path: Path, pages: list[list[tuple[str, str]]]) -> Path:
    """Pages of ("h", heading) / ("b", body) blocks, a running head and a footer."""
    doc = pymupdf.open()
    for number, blocks in enumerate(pages, start=1):
        page = doc.new_page()
        y = 72
        for kind, text in blocks:
            if kind == "h":
                page.insert_text((72, y + 20), text, fontsize=22, fontname="hebo")
                y += 50
            else:
                page.insert_textbox(pymupdf.Rect(72, y, 523, y + 160), text, fontsize=11)
                y += 175
        page.insert_text((290, 40), f"Running Head {number}", fontsize=8)
        page.insert_text((72, 810), _FOOTER, fontsize=7)
    doc.set_toc([[1, "Chapter One", 1], [1, "Chapter Two", 2]])
    doc.set_metadata({"title": "Tiny PDF", "author": "Ada Author"})
    doc.save(path)
    return path


def test_read_book_from_layout_and_outline(tmp_path: Path) -> None:
    pages: list[list[tuple[str, str]]] = [
        [("h", "Chapter One"), ("b", _BODY), ("b", _BODY)],
        [("b", _BODY), ("h", "Chapter Two"), ("b", _BODY)],
        [("b", _BODY)],
    ]
    book = read_book(_write_pdf(tmp_path / "tiny.pdf", pages))
    assert (book.title, book.author) == ("Tiny PDF", "Ada Author")
    assert book.cover is not None
    assert book.cover.startswith(b"\xff\xd8")
    assert book.cover_mime == "image/jpeg"
    assert [c.title for c in book.chapters] == ["Chapter One", "Chapter Two"]
    # Chapter Two starts at its heading mid-page 2, not at the page top.
    one, two = book.chapters
    assert [p.kind for p in one.paragraphs] == [H, B, B, B]
    assert two.paragraphs[0] == Paragraph("Chapter Two", H)
    assert two.source_ids == ("pdf#p2h0",)
    text = " ".join(p.text for c in book.chapters for p in c.paragraphs)
    assert _FOOTER not in text
    assert "Running Head" not in text


def test_pdf_without_text_raises(tmp_path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page()
    path = tmp_path / "blank.pdf"
    doc.save(path)
    with pytest.raises(E2AudiobookError, match="no readable text"):
        read_book(path)
