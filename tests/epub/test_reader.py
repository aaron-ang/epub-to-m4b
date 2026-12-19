from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Mapping
from pathlib import Path

import pytest

from e2audiobook.book import ParagraphKind
from e2audiobook.epub.reader import read_book, read_spine
from e2audiobook.errors import E2AudiobookError
from e2audiobook.synth.orchestrator import book_to_sentences
from tests.conftest import CONTAINER_XML, COVER_BYTES
from tests.helpers import xhtml


def test_read_book_metadata(tiny_epub: Path) -> None:
    book = read_book(tiny_epub)
    assert book.title == "Tiny Book"
    assert book.author == "Ada Author"
    assert book.cover == COVER_BYTES
    assert book.cover_mime == "image/jpeg"
    assert book.source_sha256 == hashlib.sha256(tiny_epub.read_bytes()).hexdigest()


def test_read_book_chapters(tiny_epub: Path) -> None:
    book = read_book(tiny_epub)
    assert [c.title for c in book.chapters] == ["One: The Beginning", "Two: The End"]
    assert book.chapters[0].source_ids == ("ch1",)
    assert book.chapters[1].source_ids == ("ch2",)
    assert book.chapters[0].paragraphs[0].kind is ParagraphKind.HEADING
    assert len(book.chapters[0].paragraphs) == 3


def test_read_book_drops_short_title_page(tiny_epub: Path) -> None:
    book = read_book(tiny_epub)
    assert all("Ada Author" not in p.text for c in book.chapters for p in c.paragraphs)


def test_read_spine_order_and_hrefs(tiny_epub: Path) -> None:
    spine = read_spine(tiny_epub)
    assert [d.id for d in spine] == ["title", "ch1", "ch2"]
    assert [d.href for d in spine] == ["title.xhtml", "ch1.xhtml", "ch2.xhtml"]
    assert spine[0].paragraphs[0].text == "Tiny Book"
    assert spine[0].epub_types == frozenset()


_HTML_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Scanned Book</dc:title>
    <dc:language>en</dc:language>
    <dc:identifier id="uid">urn:uuid:9012</dc:identifier>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="p1" href="page_1.html" media-type="text/html"/>
    <item id="p2" href="page_2.html" media-type="text/html"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="p1"/>
    <itemref idref="p2"/>
  </spine>
</package>
"""

_EMPTY_NCX = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="urn:uuid:9012"/></head>
  <docTitle><text>Scanned Book</text></docTitle>
  <navMap/>
</ncx>
"""


def _zip_epub(path: Path, opf: str, ncx: str, docs: Mapping[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", CONTAINER_XML)
        zf.writestr("OEBPS/content.opf", opf)
        zf.writestr("OEBPS/toc.ncx", ncx)
        for name, content in docs.items():
            zf.writestr(f"OEBPS/{name}", content)
    return path


def _scanned_epub(path: Path, body: str) -> Path:
    pages = {name: xhtml(body) for name in ("page_1.html", "page_2.html")}
    return _zip_epub(path, _HTML_OPF, _EMPTY_NCX, pages)


def test_text_html_spine_items_are_read(tmp_path: Path) -> None:
    # Internet Archive scans declare their pages as text/html, which ebooklib
    # types as unknown rather than as documents; the pages are still the book.
    path = _scanned_epub(tmp_path / "scanned.epub", f"<p>{_BODY}</p>")
    assert [d.id for d in read_spine(path)] == ["p1", "p2"]
    book = read_book(path)
    assert [c.source_ids for c in book.chapters] == [("p1", "p2")]


_FRAG_NCX = _EMPTY_NCX.replace(
    "<navMap/>",
    """<navMap>
    <navPoint id="n1" playOrder="1">
      <navLabel><text>One</text></navLabel><content src="page_1.html"/>
    </navPoint>
    <navPoint id="n2" playOrder="2">
      <navLabel><text>Two</text></navLabel><content src="page_1.html#two"/>
    </navPoint>
  </navMap>""",
)


def test_toc_fragment_splits_document(tmp_path: Path) -> None:
    body = f"<h1>One</h1><p>{_BODY}</p><h1 id='two'>Two</h1><p>{_BODY}</p>"
    pages = {"page_1.html": xhtml(body), "page_2.html": xhtml("")}
    book = read_book(_zip_epub(tmp_path / "frag.epub", _HTML_OPF, _FRAG_NCX, pages))
    assert [c.title for c in book.chapters] == ["One", "Two"]
    assert book.chapters[1].source_ids == ("p1#two", "p2")


def test_book_without_text_raises(tmp_path: Path) -> None:
    path = _scanned_epub(tmp_path / "empty.epub", "")
    with pytest.raises(E2AudiobookError, match="no readable text"):
        read_book(path)


_NOTES_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Noted Book</dc:title>
    <dc:language>en</dc:language>
    <dc:identifier id="uid">urn:uuid:5678</dc:identifier>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="notes" href="notes.xhtml" media-type="application/xhtml+xml"/>
    <item id="refs" href="refs.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="ch1"/>
    <itemref idref="notes"/>
    <itemref idref="refs"/>
  </spine>
</package>
"""

_NOTES_NCX = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="urn:uuid:5678"/></head>
  <docTitle><text>Noted Book</text></docTitle>
  <navMap>
    <navPoint id="n1" playOrder="1">
      <navLabel><text>One</text></navLabel><content src="ch1.xhtml"/>
    </navPoint>
    <navPoint id="n2" playOrder="2">
      <navLabel><text>Notes</text></navLabel><content src="notes.xhtml"/>
    </navPoint>
  </navMap>
</ncx>
"""

_BODY = " ".join(["The narrator reads this sentence aloud to the listener."] * 5)


def _build_noted_epub(path: Path) -> Path:
    docs = {
        "ch1.xhtml": xhtml(
            f"<h1>One</h1><p>{_BODY}<sup><a href='notes.xhtml#n1' id='r1'>1</a></sup></p>"
            f"<p>Wealth is assets that earn while you sleep. [78]</p>"
            f"<p>See https://fs.blog/naval-ravikant/ for more.</p>"
        ),
        "notes.xhtml": xhtml(f"<h1>Notes</h1><p id='n1'><a href='ch1.xhtml#r1'>1.</a> {_BODY}</p>"),
        "refs.xhtml": xhtml(
            f"<section epub:type='bibliography'><h1>Works</h1><p>{_BODY}</p></section>"
        ),
    }
    return _zip_epub(path, _NOTES_OPF, _NOTES_NCX, docs)


def test_note_and_reference_chapters_are_excluded(tmp_path: Path) -> None:
    # notes.xhtml and refs.xhtml are dropped as chapters (structural exclusion);
    # in ch1's own text only the bare bracketed marker is stripped; a note-ref
    # link without note semantics and a URL are narrated as NeMo renders them.
    book = read_book(_build_noted_epub(tmp_path / "noted.epub"))
    assert [c.title for c in book.chapters] == ["One"]
    assert book.chapters[0].source_ids == ("ch1",)
    sentences = [s.text for s in book_to_sentences(book)[0]]
    assert sentences[-3:] == [
        "The narrator reads this sentence aloud to the listener.one",
        "Wealth is assets that earn while you sleep.",
        "See HTTPS colon slash slash fs dot BLOG slash NAVAL-ravikant slash for more.",
    ]
