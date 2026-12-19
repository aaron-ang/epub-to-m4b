from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from e2audiobook.book import Chapter, Paragraph, ParagraphKind
from e2audiobook.chapters import (
    REPEATED_EDGE_MAX_WORDS,
    REPEATED_EDGE_MIN_DOCS,
    SpineDoc,
    TocEntry,
    build_chapters,
    flatten_toc,
    map_toc_to_spine,
    remove_running_headers,
    strip_repeated_edges,
)

H = ParagraphKind.HEADING
B = ParagraphKind.BODY
LONG = "Sentence of narration that carries the story forward. " * 6  # well over DEFAULT_MIN_CHARS
TITLE = "Outliers, The Story of Success"


def doc(
    id_: str,
    *paras: tuple[str, ParagraphKind] | str,
    href: str | None = None,
    types: frozenset[str] = frozenset(),
    anchors: dict[str, int] | None = None,
) -> SpineDoc:
    ps = [Paragraph(p, B) if isinstance(p, str) else Paragraph(*p) for p in paras]
    return SpineDoc(id_, href or f"{id_}.xhtml", ps, types, anchors or {})


def toc(*items: tuple[str, str] | tuple[str, str, int]) -> list[TocEntry]:
    return [TocEntry(t, h, d[0] if d else 1) for t, h, *d in items]


def titles(chapters: Sequence[Chapter]) -> list[str]:
    return [c.title for c in chapters]


# --- flatten_toc -----------------------------------------------------------


class Link:
    def __init__(self, href: str, title: str) -> None:
        self.href = href
        self.title = title


class Section:
    def __init__(self, title: str, href: str = "") -> None:
        self.title = title
        self.href = href


def test_flatten_toc_nested_depths() -> None:
    nested = [
        Link("a.xhtml", "A"),
        (Section("Part", "p.xhtml"), [Link("b.xhtml", "B"), (Section("Sub", "s.xhtml"), [])]),
    ]
    assert flatten_toc(nested) == [
        TocEntry("A", "a.xhtml", 1),
        TocEntry("Part", "p.xhtml", 1),
        TocEntry("B", "b.xhtml", 2),
        TocEntry("Sub", "s.xhtml", 2),
    ]


def test_flatten_toc_skips_hrefless_sections() -> None:
    assert flatten_toc([(Section("No link"), [Link("x.xhtml", "X")])]) == [
        TocEntry("X", "x.xhtml", 2)
    ]


# --- map_toc_to_spine -------------------------------------------------------


def test_map_strips_fragment_and_matches_basename() -> None:
    docs = [doc("a", href="text/a.xhtml"), doc("b", href="text/b.xhtml")]
    entries = toc(("A", "text/a.xhtml#frag"), ("B", "../text/b.xhtml"), ("C", "b.xhtml"))
    assert [(i, e.title) for i, e in map_toc_to_spine(entries, docs)] == [(0, "A"), (1, "B")]


def test_map_drops_unresolved_and_backwards() -> None:
    docs = [doc("a"), doc("b"), doc("c")]
    entries = toc(("C", "c.xhtml"), ("A", "a.xhtml"), ("Z", "zzz.xhtml"))
    assert [i for i, _ in map_toc_to_spine(entries, docs)] == [2]


# --- split_at_anchors ------------------------------------------------------


def test_toc_fragment_resolved_by_file_name_still_splits() -> None:
    c = doc("c", ("One", H), LONG, ("Two", H), LONG, href="Text/c.xhtml", anchors={"two": 2})
    chapters = build_chapters([c], toc(("One", "c.xhtml"), ("Two", "c.xhtml#two")), TITLE)
    assert titles(chapters) == ["One", "Two"]


def test_toc_relative_to_another_folder_resolves_shared_file_names() -> None:
    one = doc("a", ("One", H), LONG, href="Text/p1/index.xhtml")
    two = doc("b", ("Two", H), LONG, href="Text/p2/index.xhtml")
    chapters = build_chapters(
        [one, two], toc(("One", "p1/index.xhtml"), ("Two", "p2/index.xhtml")), TITLE
    )
    assert titles(chapters) == ["One", "Two"]


@pytest.mark.parametrize(
    ("spine", "target"),
    [
        (["index.xhtml", "Text/p1/index.xhtml"], "p1/index.xhtml"),  # most shared segments
        (["cover.xhtml", "xhtml/ch1.xhtml"], "Text/ch1.xhtml"),  # file name only
        (["cover.xhtml", "Text/ch1.xhtml"], "OEBPS/Text/ch1.xhtml"),  # TOC path longer
    ],
)
def test_toc_path_resolves_to_the_closest_spine_path(spine: list[str], target: str) -> None:
    docs = [doc(f"d{i}", (f"T{i}", H), LONG, href=h) for i, h in enumerate(spine)]
    chapters = build_chapters(docs, toc(("Front", spine[0]), ("Target", target)), TITLE)
    assert titles(chapters) == ["Front", "Target"]
    assert chapters[1].source_ids == ("d1",)


def test_toc_entry_for_an_excluded_doc_does_not_resolve_to_a_namesake() -> None:
    cover = doc("c", ("Cover", H), href="cover/index.xhtml", types=frozenset({"cover"}))
    one = doc("a", ("One", H), LONG, href="ch1/index.xhtml")
    entries = toc(("Cover", "cover/index.xhtml"), ("Chapter 1", "ch1/index.xhtml"))
    assert titles(build_chapters([cover, one], entries, TITLE)) == ["Chapter 1"]


def test_excluded_namesake_does_not_block_an_equally_close_kept_doc() -> None:
    cover = doc("c", ("Cover", H), href="cover/index.xhtml", types=frozenset({"cover"}))
    body = doc("b", ("One", H), LONG, ("Two", H), LONG, href="body/index.xhtml", anchors={"c2": 2})
    entries = toc(("One", "index.xhtml#c1"), ("Two", "index.xhtml#c2"))
    assert titles(build_chapters([cover, body], entries, TITLE)) == ["One", "Two"]


def test_file_name_shared_by_two_paths_resolves_neither() -> None:
    one = doc("a", ("One", H), LONG, ("Sec", H), LONG, href="p1/index.xhtml", anchors={"s": 2})
    two = doc("b", ("Two", H), LONG, ("Sec", H), LONG, href="p2/index.xhtml", anchors={"s": 2})
    entries = toc(("One", "p1/index.xhtml"), ("Two", "p2/index.xhtml"), ("Sec", "index.xhtml#s"))
    chapters = build_chapters([one, two], entries, TITLE)
    assert titles(chapters) == ["One", "Two"]
    assert [c.source_ids for c in chapters] == [("a",), ("b",)]


def test_toc_fragment_starts_chapter_mid_document() -> None:
    c = doc("c", ("One", H), LONG, ("Two", H), LONG, anchors={"two": 2})
    chapters = build_chapters([c], toc(("One", "c.xhtml"), ("Two", "c.xhtml#two")), TITLE)
    assert titles(chapters) == ["One", "Two"]
    assert chapters[1].paragraphs[0].text == "Two"
    assert chapters[0].source_ids == ("c",)
    assert chapters[1].source_ids == ("c#two",)


def test_unknown_or_leading_fragment_keeps_document_whole() -> None:
    c = doc("c", ("One", H), LONG, ("Two", H), LONG, anchors={"top": 0})
    entries = toc(("One", "c.xhtml#top"), ("Two", "c.xhtml#nope"))
    chapters = build_chapters([c], entries, TITLE)
    assert titles(chapters) == ["One"]
    assert chapters[0].source_ids == ("c",)


def test_fragments_deeper_than_toc_depth_do_not_split() -> None:
    c = doc("c", ("One", H), LONG, ("1.1", H), LONG, anchors={"s": 2})
    entries = toc(("One", "c.xhtml", 1), ("1.1", "c.xhtml#s", 2))
    assert [ch.source_ids for ch in build_chapters([c], entries, TITLE)] == [("c",)]


# --- build_chapters: TOC mode ----------------------------------------------


def test_toc_mapping_spine_ranges_and_source_ids() -> None:
    docs = [doc("a", LONG), doc("a2", LONG), doc("b", LONG), doc("c", LONG)]
    chapters = build_chapters(docs, toc(("One", "a.xhtml"), ("Two", "c.xhtml")), "Book")
    assert titles(chapters) == ["One", "Two"]
    assert chapters[0].source_ids == ("a", "a2", "b")
    assert chapters[1].source_ids == ("c",)


def test_front_matter_before_toc_kept_only_when_long() -> None:
    short = [doc("front", "Title page"), doc("a", LONG)]
    assert titles(build_chapters(short, toc(("One", "a.xhtml")), "Book")) == ["One"]
    long_front = [doc("front", ("Preface", H), LONG), doc("a", LONG)]
    assert titles(build_chapters(long_front, toc(("One", "a.xhtml")), "Book")) == ["Preface", "One"]


def test_front_matter_named_contents_dropped() -> None:
    docs = [doc("front", ("Contents", H), LONG), doc("a", LONG)]
    assert titles(build_chapters(docs, toc(("One", "a.xhtml")), "Book")) == ["One"]


def test_epub_type_exclusion() -> None:
    docs = [
        doc("cover", LONG, types=frozenset({"cover"})),
        doc("copy", LONG, types=frozenset({"frontmatter", "copyright-page"})),
        doc("pref", LONG, types=frozenset({"frontmatter", "preface"})),
        doc("a", LONG, types=frozenset({"bodymatter", "chapter"})),
    ]
    entries = toc(("Cover", "cover.xhtml"), ("Preface", "pref.xhtml"), ("One", "a.xhtml"))
    chapters = build_chapters(docs, entries, "Book")
    assert titles(chapters) == ["Preface", "One"]
    assert chapters[0].source_ids == ("pref",)


def test_front_matter_labels_dropped_without_epub_types() -> None:
    docs = [doc("t", LONG), doc("c", LONG), doc("toc", LONG), doc("a", LONG)]
    entries = toc(
        ("Title Page", "t.xhtml"),
        ("Copyright", "c.xhtml"),
        ("Contents", "toc.xhtml"),
        ("One", "a.xhtml"),
    )
    assert titles(build_chapters(docs, entries, "Book")) == ["One"]


def test_note_and_source_list_labels_dropped_without_epub_types() -> None:
    docs = [doc("a", LONG), doc("n", LONG), doc("r", LONG), doc("s", LONG), doc("b", LONG)]
    entries = toc(
        ("One", "a.xhtml"),
        ("Notes", "n.xhtml"),
        ("References", "r.xhtml"),
        ("Sources", "s.xhtml"),
        ("About the Author", "b.xhtml"),
    )
    chapters = build_chapters(docs, entries, "Book")
    assert titles(chapters) == ["One", "About the Author"]
    assert [c.source_ids for c in chapters] == [("a",), ("b",)]


def test_index_label_dropped_without_epub_types() -> None:
    docs = [doc("a", LONG), doc("i", LONG)]
    chapters = build_chapters(docs, toc(("One", "a.xhtml"), ("Index", "i.xhtml")), "Book")
    assert titles(chapters) == ["One"]
    assert [c.source_ids for c in chapters] == [("a",)]


def test_doc_left_empty_by_note_list_semantics_excluded() -> None:
    # epub/html.py already dropped the note list; only its heading is left.
    notes = doc("n", ("Notes", H), types=frozenset({"endnotes"}))
    mixed = doc("m", ("Two", H), LONG, types=frozenset({"endnotes"}))
    chapters = build_chapters([doc("a", LONG), notes, mixed], [], "Book")
    assert titles(chapters) == ["Sentence of narration that carries the story forward.", "Two"]
    assert [c.source_ids for c in chapters] == [("a",), ("m",)]


def test_bare_number_and_truncated_labels_fold_into_previous() -> None:
    docs = [doc("a", LONG), doc("s1", LONG), doc("s2", LONG), doc("q", LONG), doc("b", LONG)]
    entries = toc(
        ("CHAPTER ONE", "a.xhtml"),
        ("1.", "s1.xhtml"),
        ("IV", "s2.xhtml"),
        ("CAVIEDES: Advise him we don't have...", "q.xhtml"),
        ("CHAPTER TWO", "b.xhtml"),
    )
    chapters = build_chapters(docs, entries, "Book")
    assert titles(chapters) == ["CHAPTER ONE", "CHAPTER TWO"]
    assert chapters[0].source_ids == ("a", "s1", "s2", "q")


def test_bare_number_chapters_after_excluded_label_are_kept() -> None:
    # Stoner: "Dedication" then chapters labelled only "I", "II", ... Folding
    # them into the excluded "Dedication" once dropped the whole novel.
    docs = [doc("intro", LONG), doc("ded", "For my wife."), doc("c1", LONG), doc("c2", LONG)]
    entries = toc(
        ("Introduction", "intro.xhtml"),
        ("Dedication", "ded.xhtml"),
        ("I", "c1.xhtml"),
        ("II", "c2.xhtml"),
    )
    chapters = build_chapters(docs, entries, "Book")
    assert titles(chapters) == ["Introduction", "I", "II"]
    assert [c.source_ids for c in chapters] == [("intro",), ("c1",), ("c2",)]


def test_toc_depth_filters_entries() -> None:
    docs = [doc("p", LONG), doc("c1", LONG), doc("c2", LONG)]
    entries = toc(("Part", "p.xhtml"), ("Ch 1", "c1.xhtml", 2), ("Ch 2", "c2.xhtml", 2))
    assert titles(build_chapters(docs, entries, "Book")) == ["Part"]
    assert titles(build_chapters(docs, entries, "Book", toc_depth=2)) == ["Part", "Ch 1", "Ch 2"]


# --- heading-mode fallback --------------------------------------------------


def test_heading_mode_when_toc_covers_too_little() -> None:
    docs = [
        doc("intro", "Short blurb."),
        doc("d1", ("Chapter 1", H), LONG, ("Chapter 2", H), LONG),
        doc("d2", LONG),
        doc("d3", ("Chapter 3", H), LONG),
        doc("d4", LONG),
    ]
    chapters = build_chapters(docs, toc(("Only", "d3.xhtml")), "Book")
    assert titles(chapters) == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert chapters[1].source_ids == ("d1", "d2")
    assert chapters[2].source_ids == ("d3", "d4")


def test_heading_mode_ignores_tiny_headings() -> None:
    docs = [doc("d1", ("Chapter 1", H), LONG, ("R2", H), LONG, ("II", H), LONG)]
    assert titles(build_chapters(docs, [], "Book")) == ["Chapter 1", "II"]


def test_toc_mode_kept_at_thirty_percent_coverage() -> None:
    docs = [doc(f"d{i}", ("Heading", H), LONG) for i in range(10)]
    entries = toc(*[(f"T{i}", f"d{i}.xhtml") for i in (0, 3, 6)])
    assert titles(build_chapters(docs, entries, "Book")) == ["T0", "T3", "T6"]


# --- running headers ---------------------------------------------------------


def make_docs(title: str, n: int, with_header: bool = True) -> list[SpineDoc]:
    return [
        doc(f"d{i}", (title if with_header else f"Chapter {i}", H), f"Text {i}.") for i in range(n)
    ]


def kept_headers(docs: list[SpineDoc]) -> list[bool]:
    return [any(p.kind is H for p in d.paragraphs) for d in docs]


def test_running_header_skips_first_occurrence() -> None:
    out = remove_running_headers(make_docs(TITLE, 5), TITLE)
    assert kept_headers(out) == [True, False, False, False, False]
    assert [d.id for d in out] == ["d0", "d1", "d2", "d3", "d4"]


def test_running_header_needs_three_hits() -> None:
    assert kept_headers(remove_running_headers(make_docs(TITLE, 2), TITLE)) == [True, True]


def test_running_header_ignores_real_chapter_titles() -> None:
    out = remove_running_headers(make_docs(TITLE, 5, with_header=False), TITLE)
    assert kept_headers(out) == [True] * 5


def test_running_header_is_case_space_and_punctuation_insensitive() -> None:
    out = remove_running_headers(make_docs("OUTLIERS,  the story of success", 3), TITLE)
    assert kept_headers(out) == [True, False, False]
    out = remove_running_headers(make_docs(TITLE, 3), "Outliers the story of success")
    assert kept_headers(out) == [True, False, False]


def test_running_header_without_title() -> None:
    assert kept_headers(remove_running_headers(make_docs(TITLE, 5), None)) == [True] * 5


def test_running_header_only_checks_first_heading() -> None:
    docs = [doc(f"d{i}", ("Chapter", H), (TITLE, H), "Text.") for i in range(4)]
    assert all(
        sum(p.kind is H for p in d.paragraphs) == 2 for d in remove_running_headers(docs, TITLE)
    )


# --- strip_repeated_edges ---------------------------------------------------

MARK = "Downloaded from http://example.org/book.pdf by guest"
PAGES = REPEATED_EDGE_MIN_DOCS


def body_texts(docs: list[SpineDoc]) -> list[list[str]]:
    return [[p.text for p in d.paragraphs] for d in docs]


def test_repeated_closing_text_is_stripped_everywhere() -> None:
    docs = [doc(f"d{i}", f"Text of page {i}. {MARK}") for i in range(PAGES)]
    docs.append(doc("fig", f"Figure 1. {MARK} Axis label"))  # mid-paragraph next to a figure
    docs.append(doc("blank", MARK))  # a watermark-only page loses its paragraph
    docs.append(doc("wrapped", f"({MARK}.)"))  # also when punctuation wraps it
    docs.append(doc("rule", "* * *"))  # punctuation it never touched stays
    assert body_texts(strip_repeated_edges(docs)) == [
        *[[f"Text of page {i}."] for i in range(PAGES)],
        ["Figure 1. Axis label"],
        [],
        [],
        ["* * *"],
    ]


def test_repeated_opening_text_is_stripped() -> None:
    words = [f"Word{i}" for i in range(PAGES)]
    docs = [doc(w, f"{MARK} {w} begins.") for w in words]
    assert body_texts(strip_repeated_edges(docs)) == [[f"{w} begins."] for w in words]


def test_repeated_edge_needs_most_docs() -> None:
    # Enough marked docs for the floor, but only a third of the book.
    docs = [
        doc(f"d{i}", f"Text {i}. {MARK}" if i < PAGES else f"Text {i}.") for i in range(3 * PAGES)
    ]
    assert strip_repeated_edges(docs) == docs


def test_standalone_copies_do_not_outvote_pasted_ones() -> None:
    standalone = [doc(f"s{i}", f"Prose of page s{i}.", MARK) for i in range(PAGES + 1)]
    pasted = [doc(f"p{i}", f"Prose of page p{i}. {MARK}") for i in range(PAGES)]
    out = body_texts(strip_repeated_edges(standalone + pasted))
    assert all(MARK not in text for texts in out for text in texts)


def test_repeated_closing_paragraph_is_kept() -> None:
    # A letter's sign-off on its own line is prose, like any watermark line.
    docs = [doc(f"d{i}", f"Letter {i}.", "Your affectionate uncle SCREWTAPE") for i in range(PAGES)]
    assert strip_repeated_edges(docs) == docs


def test_watermark_longer_than_counted_run_is_stripped() -> None:
    long_mark = " ".join(f"w{j}" for j in range(REPEATED_EDGE_MAX_WORDS + 5))
    docs = [doc(f"d{i}", f"Prose of page {i}. {long_mark}") for i in range(PAGES)]
    assert body_texts(strip_repeated_edges(docs)) == [[f"Prose of page {i}."] for i in range(PAGES)]


def test_formula_opening_most_but_not_nearly_all_chapters_is_kept() -> None:
    formula = "And the voice spoke unto the people, saying,"
    docs = [
        doc(f"d{i}", f"{formula} word{i} follows." if i % 4 else f"Other start {i}.")
        for i in range(2 * PAGES)
    ]
    assert strip_repeated_edges(docs) == docs


def test_repeated_paragraph_is_not_an_edge() -> None:
    docs = [doc(f"d{i}", LONG) for i in range(PAGES)]
    assert strip_repeated_edges(docs) == docs


def test_refrain_in_a_short_book_is_kept() -> None:
    docs = [doc(f"d{i}", f"Story {i}, {MARK}") for i in range(REPEATED_EDGE_MIN_DOCS - 1)]
    assert strip_repeated_edges(docs) == docs


def test_short_repeated_edge_is_kept() -> None:
    docs = [doc(f"d{i}", f"Story {i}. The end.") for i in range(PAGES)]
    assert strip_repeated_edges(docs) == docs


def test_headings_are_never_stripped_but_table_rows_are() -> None:
    docs = [doc(f"d{i}", f"{MARK} word{i} begins.") for i in range(PAGES)]
    docs.append(doc("h", (MARK, H), (f"cell | {MARK}", ParagraphKind.TABLE_ROW)))
    assert body_texts(strip_repeated_edges(docs))[-1] == [MARK, "cell |"]


def test_book_with_mostly_headed_docs_is_left_alone() -> None:
    # A devotional: a doc per day, each opening with a heading and closing
    # its prayer the same way.
    amen = "In the holy name, Amen."
    docs = [doc(f"d{i}", (f"Day {i}", H), f"Prayer {i}. {amen}") for i in range(2 * PAGES)]
    assert strip_repeated_edges(docs) == docs


@pytest.mark.parametrize("every", [2, 4])
def test_both_watermark_versions_are_stripped(every: int) -> None:
    docs = [
        doc(f"d{i}", f"Prose {i}. University of Foo. {MARK}" if i % every else f"Prose {i}. {MARK}")
        for i in range(4 * PAGES)
    ]
    out = body_texts(strip_repeated_edges(docs))
    assert out[:2] == [["Prose 0."], ["Prose 1."]]


@pytest.mark.parametrize("variant", [lambda i: "devoted", lambda i: f"rare{i}"])
def test_versions_of_a_standalone_sign_off_are_kept(variant: Callable[[int], str]) -> None:
    tail = "uncle, the Senior Tempter SCREWTAPE"
    docs = [
        doc(f"d{i}", f"Letter {i}.", f"Your {'affectionate' if i % 3 else variant(i)} {tail}")
        for i in range(4 * PAGES)
    ]
    assert strip_repeated_edges(docs) == docs


def test_watermark_wrapped_in_punctuation_is_stripped() -> None:
    docs = [doc(f"d{i}", f"Text of page {i}. {MARK}") for i in range(PAGES)]
    docs.append(doc("fig", f"Figure 1 ({MARK}) axis; {MARK}s, {MARK}'s, pre-{MARK}, l'{MARK} stay"))
    assert body_texts(strip_repeated_edges(docs))[-1] == [
        f"Figure 1 () axis; {MARK}s, {MARK}'s, pre-{MARK}, l'{MARK} stay"
    ]


def test_book_with_a_toc_entry_per_doc_is_left_alone() -> None:
    # Day titles styled as plain paragraphs: no headings, but the TOC names each day.
    amen = "In the holy name, Amen."
    docs = [doc(f"d{i}", f"Day {i}", f"Prayer {i}. {amen}") for i in range(2 * PAGES)]
    entries = toc(*[(f"Day {i}", f"d{i}.xhtml", 2) for i in range(2 * PAGES)])
    chapters = build_chapters(docs, entries, "Book")
    assert all(c.paragraphs[-1].text.endswith(amen) for c in chapters)


def test_book_without_toc_or_headings_warns(caplog: pytest.LogCaptureFixture) -> None:
    build_chapters([doc("a", LONG), doc("b", LONG)], [], "Book")
    assert "Book has no table of contents or chapter headings" in caplog.text
    caplog.clear()
    build_chapters([doc("a", ("One", H), LONG)], [], "Book")
    assert caplog.text == ""


# --- stub merge and titles ---------------------------------------------------


def test_stub_merges_forward_with_prefixed_title() -> None:
    docs = [doc("p", ("PART 1", H)), doc("a", ("CHAPTER 1", H), LONG), doc("b", LONG)]
    entries = toc(("PART 1", "p.xhtml"), ("CHAPTER 1", "a.xhtml"), ("CHAPTER 2", "b.xhtml"))
    chapters = build_chapters(docs, entries, "Book")
    assert titles(chapters) == ["PART 1 — CHAPTER 1", "CHAPTER 2"]
    assert chapters[0].source_ids == ("p", "a")
    assert chapters[0].paragraphs[0].text == "PART 1"


def test_stub_titled_like_book_does_not_prefix() -> None:
    docs = [doc("t", (TITLE, H)), doc("a", LONG)]
    entries = toc((TITLE, "t.xhtml"), ("INTRODUCTION", "a.xhtml"))
    assert titles(build_chapters(docs, entries, "Outliers the story of success")) == [
        "INTRODUCTION"
    ]


def test_trailing_stub_merges_backward() -> None:
    docs = [doc("a", LONG), doc("z", "The end.")]
    chapters = build_chapters(docs, toc(("One", "a.xhtml"), ("Fin", "z.xhtml")), "Book")
    assert titles(chapters) == ["One"]
    assert chapters[0].source_ids == ("a", "z")


def test_min_chars_controls_stub_threshold() -> None:
    docs = [doc("a", LONG), doc("b", "Tiny " * 20)]
    entries = toc(("One", "a.xhtml"), ("Two", "b.xhtml"))
    assert titles(build_chapters(docs, entries, "Book", min_chars=50)) == ["One", "Two"]
    assert titles(build_chapters(docs, entries, "Book", min_chars=200)) == ["One"]


def test_title_falls_back_to_heading_then_sentence_then_number() -> None:
    docs = [
        doc("a", ("Real Heading", H), LONG),
        doc("b", "First sentence here. Second sentence."),
        doc("b2", LONG),
        doc("c", ("", B)),
        doc("c2", LONG),
    ]
    entries = toc(("", "a.xhtml"), ("", "b.xhtml"), ("", "c.xhtml"))
    got = titles(build_chapters(docs, entries, "Book"))
    assert got[:2] == ["Real Heading", "First sentence here."]
    assert got[2].startswith(("Chapter 3", "Sentence of narration"))


def test_sentence_title_truncated_to_140_bytes_with_ellipsis() -> None:
    sentence = "é" * 200 + " tail word."
    docs = [doc("a", sentence + " " + LONG)]
    (chapter,) = build_chapters(docs, toc(("", "a.xhtml")), "Book")
    assert chapter.title.endswith("…")
    assert len(chapter.title.encode()) <= 140


def test_empty_title_never_returned() -> None:
    docs = [doc("a", LONG)]
    (chapter,) = build_chapters(docs, [], "Book")
    assert chapter.title
