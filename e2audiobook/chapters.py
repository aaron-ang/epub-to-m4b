"""Chapter detection: TOC mapping, heading fallback, running headers and
repeated edge text, stub merge."""

from __future__ import annotations

import logging
import posixpath
import re
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import pairwise
from typing import Any

from e2audiobook.book import Chapter, Paragraph, ParagraphKind
from e2audiobook.errors import E2AudiobookError

logger = logging.getLogger(__name__)

# epub:type tokens marking documents that are never read aloud.
EXCLUDED_TYPES = frozenset(
    {
        "cover",
        "toc",
        "landmark",
        "landmarks",
        "titlepage",
        "copyright-page",
        "colophon",
        "dedication",
        "acknowledgments",
        "acknowledgements",
        "glossary",
        "index",
        "bibliography",
        "frontmatter",
        "backmatter",
    }
)
# epub:type tokens of note and source lists. epub/html.py drops their elements
# from the text; a document they leave with no body text is excluded whole, so
# its remaining heading does not become a chapter.
NOTE_LIST_TYPES = frozenset({"footnotes", "endnotes", "rearnotes", "bibliography"})
# A document carrying one of these is read even if it also carries an excluded token
# (publishers often tag "frontmatter preface").
KEPT_TYPES = frozenset(
    {
        "bodymatter",
        "chapter",
        "part",
        "preface",
        "foreword",
        "introduction",
        "prologue",
        "epilogue",
        "afterword",
        "conclusion",
        "appendix",
    }
)
# TOC labels for front/back matter (including note and source lists) in books that
# carry no epub:type at all.
EXCLUDED_LABELS = frozenset(
    {
        "cover",
        "title page",
        "titlepage",
        "copyright",
        "copyright page",
        "copyright notice",
        "contents",
        "table of contents",
        "also by",
        "about the publisher",
        "credits",
        "newsletter sign-up",
        "begin reading",
        "dedication",
        "notes",
        "endnotes",
        "references",
        "bibliography",
        "sources",
        "index",
    }
)
MIN_TOC_COVERAGE = 0.30
MAX_TITLE_BYTES = 140
RUNNING_HEADER_MIN_DOCS = 3
# Text that opens or closes the edge paragraph of at least this share of text
# docs is a watermark or running footer pasted into the body (common in
# page-per-doc OCR exports), not prose, and is stripped from every doc. High
# so a formula that opens many chapters (scripture, liturgy) stays read.
REPEATED_EDGE_MIN_SHARE = 0.8
# Fewest docs repeated edge text must be pasted onto prose in. Page-per-doc
# exports have hundreds of docs; a book with one doc per chapter can close
# most chapters with the same refrain, but rarely has this many chapters.
REPEATED_EDGE_MIN_DOCS = 50
# Page exports put a heading or TOC entry on few pages; a book whose docs
# mostly have one has a doc per chapter or entry (a devotional's days), where
# a repeated closing line ("Amen.") is prose. Above this share of headed docs
# nothing is stripped.
REPEATED_EDGE_MAX_HEADED_SHARE = 0.5
# Shortest repeated edge text stripped, so a common closing word or phrase
# shared by chance ("the end.") is kept.
REPEATED_EDGE_MIN_CHARS = 20
# Longest repeated edge text counted per doc, in words. Longer text is found
# by growing a counted run while most copies share the word before it.
REPEATED_EDGE_MAX_WORDS = 40
# Depth 1 = only top-level TOC entries start chapters; nested entries stay
# inside their parent.
DEFAULT_TOC_DEPTH = 1
# About a couple of sentences of body text. Anything shorter is a stub such
# as a part-title page, not a chapter, and merges into its neighbour.
DEFAULT_MIN_CHARS = 200

_BARE_NUMBER_RE = re.compile(r"^(?:\d{1,3}|[ivxlcdm]{1,7})\s*[.:)]?$", re.IGNORECASE)
# Labels calibre generates from truncated paragraph text; they mark sections, not chapters.
_TRUNCATED_LABEL_RE = re.compile(r"\.\.\.$")
MIN_HEADING_KEY_CHARS = 3
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s")
_NON_WORD_RE = re.compile(r"[^\w\s]")
# A repeated edge is stripped as whole tokens: after whitespace or an opening
# bracket or double/curly quote (not an apostrophe: "l'mark"), and before
# whitespace or closing punctuation that ends the token, so "(mark)" matches
# but "mark's", "pre-mark" and "mark.au" don't.
_EDGE_START = r"(?<![^\s(\[\"\u201c\u2018])"
_EDGE_END = r"(?=$|\s|[)\]\"'\u201d\u2019,;:.!?]+(?:\s|$))"


@dataclass(frozen=True, slots=True)
class SpineDoc:
    id: str
    href: str
    paragraphs: list[Paragraph]
    epub_types: frozenset[str]
    # Element id -> index of the paragraph it falls on; TOC fragments split here.
    anchors: Mapping[str, int] = field(default_factory=dict)

    @property
    def body_chars(self) -> int:
        return sum(len(p.text) for p in self.paragraphs if p.kind is not ParagraphKind.HEADING)


@dataclass(frozen=True, slots=True)
class TocEntry:
    title: str
    href: str
    depth: int


class _TitleSource(Enum):
    TOC = auto()
    HEADING = auto()
    SENTENCE = auto()
    NONE = auto()


@dataclass(slots=True)
class _Draft:
    title: str
    source: _TitleSource
    docs: list[SpineDoc]
    paragraphs: list[Paragraph]

    @property
    def body_chars(self) -> int:
        return sum(len(p.text) for p in self.paragraphs if p.kind is not ParagraphKind.HEADING)


def flatten_toc(toc: Sequence[Any], depth: int = 1) -> list[TocEntry]:
    """Flatten ebooklib's nested toc (Link | Section | (Section, [children])) in reading order."""
    out: list[TocEntry] = []
    for entry in toc:
        if isinstance(entry, tuple | list):
            head, children = entry[0], entry[1] if len(entry) > 1 else []
            out.extend(flatten_toc([head], depth))
            out.extend(flatten_toc(children, depth + 1))
            continue
        href = getattr(entry, "href", None)
        title = getattr(entry, "title", None)
        if href and title is not None:
            out.append(TocEntry(" ".join(str(title).split()), str(href), depth))
    return out


def build_chapters(
    spine: Sequence[SpineDoc],
    toc: Sequence[TocEntry],
    book_title: str,
    *,
    toc_depth: int = DEFAULT_TOC_DEPTH,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chapter]:
    entries = [e for e in toc if e.depth <= toc_depth]
    kept = [d for d in spine if not is_excluded_doc(d)]
    # Excluded docs still claim their hrefs, so a TOC entry for the cover
    # cannot resolve to another doc that merely shares its file name.
    dropped = [_norm_href(d.href) for d in spine if is_excluded_doc(d)]
    docs = remove_running_headers(split_at_anchors(kept, entries, dropped), book_title)
    # Any TOC entry, at any depth, marks the doc it starts as a chapter or entry.
    lookup = _HrefLookup(docs, dropped)
    toc_docs = {i for e in toc if (i := lookup.find(e.href)) is not None}
    docs = strip_repeated_edges(docs, toc_docs)
    starts = map_toc_to_spine(entries, docs, dropped)
    text_docs = [i for i, d in enumerate(docs) if d.body_chars > 0]
    covered = {i for i, _ in starts if i in text_docs}
    drafts = (
        _toc_drafts(docs, starts, min_chars)
        if text_docs and len(covered) / len(text_docs) >= MIN_TOC_COVERAGE
        else _heading_drafts(docs, min_chars)
    )
    if not any(d.source in {_TitleSource.TOC, _TitleSource.HEADING} for d in drafts):
        logger.warning(
            "warning: %s has no table of contents or chapter headings, so it is one "
            "chapter; an edition with them (such as the publisher's PDF) chapters properly",
            book_title,
        )
    drafts = _merge_stubs(drafts, min_chars, book_title)
    chapters = [_finish(d, n) for n, d in enumerate(drafts, start=1)]
    if not chapters:
        raise E2AudiobookError("no readable text found")

    return chapters


def is_excluded_doc(doc: SpineDoc) -> bool:
    if doc.epub_types & NOTE_LIST_TYPES and doc.body_chars == 0:
        return True
    return bool(doc.epub_types & EXCLUDED_TYPES) and not (doc.epub_types & KEPT_TYPES)


def split_at_anchors(
    docs: Sequence[SpineDoc], entries: Sequence[TocEntry], dropped: Sequence[str] = ()
) -> list[SpineDoc]:
    """Cut each doc where a TOC entry's fragment lands mid-document, so that
    entry's chapter starts at its anchor instead of the top of the file. A
    piece's id and href keep the fragment, so ``map_toc_to_spine`` resolves
    the entry to that piece. Unknown fragments, and fragments on the first
    paragraph or past the last, leave the doc whole. Hrefs resolve as in
    ``map_toc_to_spine``: by path, else by file name."""
    lookup = _HrefLookup(docs, dropped)
    cuts: dict[str, list[str]] = {}
    for entry in entries:
        path, _, fragment = entry.href.partition("#")
        i = lookup.find(path)
        doc = None if i is None else docs[i]
        if doc is None or not 0 < doc.anchors.get(fragment, 0) < len(doc.paragraphs):
            continue
        fragments = cuts.setdefault(doc.href, [])
        if fragment not in fragments:
            fragments.append(fragment)
    out: list[SpineDoc] = []
    for doc in docs:
        starts: dict[int, str] = {}
        for fragment in cuts.get(doc.href, []):
            starts.setdefault(doc.anchors[fragment], fragment)
        for a, b in pairwise([0, *sorted(starts), len(doc.paragraphs)]):
            suffix = f"#{starts[a]}" if a in starts else ""
            out.append(
                SpineDoc(doc.id + suffix, doc.href + suffix, doc.paragraphs[a:b], doc.epub_types)
            )
    return out


def map_toc_to_spine(
    entries: Sequence[TocEntry], docs: Sequence[SpineDoc], dropped: Sequence[str] = ()
) -> list[tuple[int, TocEntry]]:
    """Resolve each entry to a spine index; drops unresolvable, duplicate, or backwards targets.

    A fragment resolves to the piece ``split_at_anchors`` cut there, otherwise
    to its document's first piece."""
    lookup = _HrefLookup(docs, dropped)
    out: list[tuple[int, TocEntry]] = []
    seen: set[int] = set()
    last = -1
    for entry in entries:
        idx = lookup.find(entry.href)
        if idx is None or idx in seen or idx < last:
            continue
        seen.add(idx)
        last = idx
        out.append((idx, entry))
    return out


class _HrefLookup:
    """Spine index by TOC href. A TOC path names the spine path equal to it,
    else the one spine path sharing the most trailing segments with it, at
    least the file name, so a TOC whose hrefs are relative to another folder
    still finds its documents (``part1/index.xhtml`` for
    ``Text/part1/index.xhtml``). A tie names neither, and so does a path
    closer to one in ``dropped`` (spine docs left out of ``docs``) than to any
    kept doc. Within the document, a fragment
    finds the piece ``split_at_anchors`` cut there, else its first piece."""

    def __init__(self, docs: Sequence[SpineDoc], dropped: Sequence[str] = ()) -> None:
        self._dropped = frozenset(dropped)
        # Path, and path with fragment, -> first spine index.
        self._index: dict[str, int] = {}
        self._paths: list[str] = []
        for i, d in enumerate(docs):
            path = _norm_href(d.href)
            _, sep, fragment = d.href.partition("#")
            if path not in self._index:
                self._paths.append(path)
            self._index.setdefault(path, i)
            self._index.setdefault(path + sep + fragment, i)

    def find(self, href: str) -> int | None:
        path = self._spine_path(_norm_href(href))
        if path is None:
            return None

        _, sep, fragment = href.partition("#")
        return self._index.get(path + sep + fragment, self._index[path])

    def _spine_path(self, path: str) -> str | None:
        if path in self._index:
            return path

        if path in self._dropped:
            return None

        shared = {p: _shared_tail(p, path) for p in self._paths}
        best = max(shared.values(), default=0)
        matches = [p for p, n in shared.items() if n == best]
        # A dropped doc closer than every kept one is what the entry names.
        closer_dropped = any(_shared_tail(p, path) > best for p in self._dropped)
        if not best or len(matches) != 1 or closer_dropped:
            return None

        return matches[0]


def _shared_tail(a: str, b: str) -> int:
    """How many trailing path segments ``a`` and ``b`` have in common."""
    n = 0
    for x, y in zip(reversed(a.split("/")), reversed(b.split("/")), strict=False):
        if x != y:
            break
        n += 1
    return n


def _norm_href(href: str) -> str:
    path = posixpath.normpath(href.split("#", 1)[0]) if href else ""
    while path.startswith("../"):
        path = path[3:]
    return path.lstrip("/") if path != "." else ""


def remove_running_headers(docs: Sequence[SpineDoc], title: str | None) -> list[SpineDoc]:
    """Drop the book title heading repeated at the top of many docs, keeping the first."""
    if not title:
        return list(docs)

    key = heading_key(title)
    hits = [i for i, d in enumerate(docs) if _first_heading_key(d) == key]
    if len(hits) < RUNNING_HEADER_MIN_DOCS:
        return list(docs)

    drop = set(hits[1:])
    out: list[SpineDoc] = []
    for i, d in enumerate(docs):
        if i not in drop:
            out.append(d)
            continue
        paras = list(d.paragraphs)
        first = next(j for j, p in enumerate(paras) if p.kind is ParagraphKind.HEADING)
        del paras[first]
        out.append(SpineDoc(d.id, d.href, paras, d.epub_types))
    return out


def strip_repeated_edges(
    docs: Sequence[SpineDoc], toc_docs: Set[int] = frozenset()
) -> list[SpineDoc]:
    """Strip text that opens the first non-heading paragraph, or closes the
    last one, of most docs (see ``REPEATED_EDGE_MIN_SHARE``) wherever it appears as
    whole words: OCR can leave the same watermark mid-paragraph next to a
    figure. A paragraph left empty is dropped. Docs in ``toc_docs`` (indexes
    a TOC entry starts) count as headed: see ``REPEATED_EDGE_MAX_HEADED_SHARE``."""
    text_docs = [i for i, d in enumerate(docs) if d.body_chars > 0]
    headed = sum(
        1
        for i in text_docs
        if i in toc_docs or any(_is_chapter_heading(p) for p in docs[i].paragraphs)
    )
    if headed > len(text_docs) * REPEATED_EDGE_MAX_HEADED_SHARE:
        return list(docs)

    min_docs = max(REPEATED_EDGE_MIN_DOCS, len(text_docs) * REPEATED_EDGE_MIN_SHARE)
    out = list(docs)
    for at_end in (False, True):
        # Longest first, so a shorter version doesn't split a longer one.
        for edge in _repeated_edges(out, min_docs, at_end=at_end):
            pattern = re.compile(_EDGE_START + re.escape(edge) + _EDGE_END)
            out = [_strip_text(d, pattern) for d in out]
    return out


def _edge_words(docs: Sequence[SpineDoc], *, at_end: bool) -> list[list[str]]:
    """The words of each doc's edge non-heading paragraph, reversed for the opening
    edge so that either edge is a suffix."""
    out: list[list[str]] = []
    for doc in docs:
        body = [p for p in doc.paragraphs if p.kind is not ParagraphKind.HEADING]
        if body:
            words = body[-1 if at_end else 0].text.split()
            out.append(words if at_end else words[::-1])
    return out


def _repeated_edges(docs: Sequence[SpineDoc], min_docs: float, *, at_end: bool) -> list[str]:
    """The longest word run at that edge shared by ``min_docs`` docs, if it
    reaches ``REPEATED_EDGE_MIN_CHARS`` and sits next to varying words. When
    most copies carry a longer version, that version comes first, then the
    shorter one every copy has."""
    edges = _edge_words(docs, at_end=at_end)
    counts = Counter(
        tuple(words[-n:])
        for words in edges
        for n in range(1, min(len(words), REPEATED_EDGE_MAX_WORDS) + 1)
    )
    shared = [
        run
        for run, count in counts.items()
        if count >= min_docs and len(" ".join(run)) >= REPEATED_EDGE_MIN_CHARS
    ]
    if not shared:
        return []

    base = list(max(shared, key=len))
    run = base
    while True:
        n = len(run)
        holders = [words for words in edges if words[-n:] == run]
        # The word next to each copy pasted onto prose. A copy that is the
        # whole paragraph doesn't vote: a repeated paragraph (a letter's
        # sign-off) looks the same as a watermark on a line of its own.
        neighbours = Counter(words[-n - 1] for words in holders if len(words) > n)
        if neighbours:
            word, count = neighbours.most_common(1)[0]
            if count * 2 >= neighbours.total() and count >= REPEATED_EDGE_MIN_DOCS:
                # Most copies share the next word: the run is longer than counted.
                run = [word, *run]
                continue
        # A watermark pasted onto prose sits next to different words. With
        # two versions of one (too few share the next word), strip the part
        # every copy has. A run that grew into whole paragraphs is a repeated
        # paragraph (a sign-off and its variants), so nothing is stripped.
        if neighbours.total() < REPEATED_EDGE_MIN_DOCS:
            return []

        runs = [run, base] if run is not base else [run]
        return [" ".join(r if at_end else r[::-1]) for r in runs]


def _strip_text(doc: SpineDoc, pattern: re.Pattern[str]) -> SpineDoc:
    paras: list[Paragraph] = []
    for p in doc.paragraphs:
        if p.kind is ParagraphKind.HEADING:
            paras.append(p)
            continue
        text = " ".join(pattern.sub("", p.text).split())
        if text == p.text:
            paras.append(p)
        # A paragraph left with only the punctuation that wrapped the copy
        # has nothing to say.
        elif any(c.isalnum() for c in text):
            paras.append(Paragraph(text, p.kind))
    if paras == doc.paragraphs:
        return doc

    return SpineDoc(doc.id, doc.href, paras, doc.epub_types)


def heading_key(text: str) -> str:
    """``text`` casefolded with punctuation dropped, for comparing titles."""
    return " ".join(_NON_WORD_RE.sub("", text.casefold()).split())


def _first_heading_key(doc: SpineDoc) -> str | None:
    heading = next((p for p in doc.paragraphs if p.kind is ParagraphKind.HEADING), None)
    return heading_key(heading.text) if heading else None


def _toc_drafts(
    docs: Sequence[SpineDoc], starts: Sequence[tuple[int, TocEntry]], min_chars: int
) -> list[_Draft]:
    starts = _fold_sections(starts)
    drafts: list[_Draft] = []
    first = starts[0][0] if starts else len(docs)
    front = _draft(None, docs[:first])
    if _keep_front(front, min_chars):
        drafts.append(front)
    for n, (start, entry) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(docs)
        if entry.title.casefold() in EXCLUDED_LABELS:
            continue
        drafts.append(_draft(entry.title, docs[start:end]))
    return drafts


def _fold_sections(starts: Sequence[tuple[int, TocEntry]]) -> list[tuple[int, TocEntry]]:
    """Drop section-label starts that fall inside a named chapter. One that
    follows an excluded label (Stoner's "Dedication", "I", "II", ...) or
    another section label is a chapter itself; folding it would hide its text
    in a span that is skipped or has no real title."""
    kept: list[tuple[int, TocEntry]] = []
    for start in starts:
        if kept and _is_section_label(start[1].title):
            previous = kept[-1][1].title
            if not _is_section_label(previous) and previous.casefold() not in EXCLUDED_LABELS:
                continue
        kept.append(start)
    return kept


def _is_section_label(title: str) -> bool:
    """Bare "1." / "IV" numbers and calibre's "text..." labels are sections inside a chapter."""
    return bool(_BARE_NUMBER_RE.match(title) or _TRUNCATED_LABEL_RE.search(title))


def _keep_front(front: _Draft, min_chars: int) -> bool:
    if front.body_chars <= min_chars:
        return False
    return _title_from_paragraphs(front.paragraphs).casefold() not in EXCLUDED_LABELS


def _is_chapter_heading(p: Paragraph) -> bool:
    """Headings too short to be titles (stray superscripts, symbols) do not open chapters."""
    if p.kind is not ParagraphKind.HEADING:
        return False
    return len(heading_key(p.text)) >= MIN_HEADING_KEY_CHARS or bool(_BARE_NUMBER_RE.match(p.text))


def _heading_drafts(docs: Sequence[SpineDoc], min_chars: int) -> list[_Draft]:
    """New chapter at every heading; text before the first heading is front matter."""
    drafts: list[_Draft] = []
    current: _Draft | None = None
    front = _Draft("", _TitleSource.NONE, [], [])
    for doc in docs:
        for p in doc.paragraphs:
            if _is_chapter_heading(p):
                current = _Draft(p.text, _TitleSource.HEADING, [doc], [p])
                drafts.append(current)
                continue
            target = current if current is not None else front
            target.paragraphs.append(p)
            if not target.docs or target.docs[-1] is not doc:
                target.docs.append(doc)
    if _keep_front(front, min_chars):
        drafts.insert(0, front)
    return drafts


def _draft(title: str | None, docs: Sequence[SpineDoc]) -> _Draft:
    paragraphs = [p for d in docs for p in d.paragraphs]
    if title:
        return _Draft(title, _TitleSource.TOC, list(docs), paragraphs)
    return _Draft("", _TitleSource.NONE, list(docs), paragraphs)


def _merge_stubs(drafts: list[_Draft], min_chars: int, book_title: str) -> list[_Draft]:
    out: list[_Draft] = []
    pending: _Draft | None = None
    for draft in drafts:
        merged = draft if pending is None else _absorb(pending, draft, book_title=book_title)
        pending = None
        if merged.body_chars < min_chars:
            pending = merged
        else:
            out.append(merged)
    if pending is not None:
        if out:
            out[-1] = _absorb(out[-1], pending, keep_first_title=True)
        else:
            out.append(pending)
    return out


def _absorb(
    head: _Draft, tail: _Draft, *, keep_first_title: bool = False, book_title: str = ""
) -> _Draft:
    """Merge `head` (earlier) into `tail`; a labelled stub prefixes the surviving title."""
    docs = head.docs + [d for d in tail.docs if d not in head.docs]
    paragraphs = head.paragraphs + tail.paragraphs
    if keep_first_title or tail.source is _TitleSource.NONE:
        return _Draft(head.title, head.source, docs, paragraphs)

    labelled = head.source in (_TitleSource.TOC, _TitleSource.HEADING) and head.title
    if labelled and heading_key(head.title) != heading_key(book_title):
        combined = f"{head.title} — {tail.title}"
        if len(combined.encode()) <= MAX_TITLE_BYTES:
            return _Draft(combined, tail.source, docs, paragraphs)

    return _Draft(tail.title, tail.source, docs, paragraphs)


def _finish(draft: _Draft, n: int) -> Chapter:
    title = draft.title if draft.source is not _TitleSource.NONE else ""
    if not title:
        title = _title_from_paragraphs(draft.paragraphs)
    if not title:
        title = f"Chapter {n}"
    return Chapter(
        title=title,
        paragraphs=tuple(draft.paragraphs),
        source_ids=tuple(d.id for d in draft.docs),
    )


def _title_from_paragraphs(paragraphs: Sequence[Paragraph]) -> str:
    heading = next((p for p in paragraphs if p.kind is ParagraphKind.HEADING), None)
    if heading:
        return heading.text

    body = next((p for p in paragraphs if p.kind is not ParagraphKind.HEADING), None)
    if body is None:
        return ""

    sentence = _SENTENCE_END_RE.split(body.text, maxsplit=1)[0]
    return _truncate(sentence, MAX_TITLE_BYTES)


def _truncate(text: str, max_bytes: int) -> str:
    if len(text.encode()) <= max_bytes:
        return text
    cut = text.encode()[: max_bytes - len("…".encode())].decode(errors="ignore")
    return cut.rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
