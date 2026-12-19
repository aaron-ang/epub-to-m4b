from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from e2audiobook import config
from e2audiobook.text.normalize import nemo_normalizer
from tests.helpers import xhtml

CONTAINER_XML = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

CONTENT_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
    <dc:title>Tiny Book</dc:title>
    <dc:creator opf:role="aut">Ada Author</dc:creator>
    <dc:language>en</dc:language>
    <dc:identifier id="uid">urn:uuid:1234</dc:identifier>
    <meta name="cover" content="cover-img"/>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="cover-img" href="cover.jpg" media-type="image/jpeg"/>
    <item id="title" href="title.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="title"/>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>
"""

TOC_NCX = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="urn:uuid:1234"/></head>
  <docTitle><text>Tiny Book</text></docTitle>
  <navMap>
    <navPoint id="n1" playOrder="1">
      <navLabel><text>One: The Beginning</text></navLabel>
      <content src="ch1.xhtml"/>
    </navPoint>
    <navPoint id="n2" playOrder="2">
      <navLabel><text>Two: The End</text></navLabel>
      <content src="ch2.xhtml#top"/>
    </navPoint>
  </navMap>
</ncx>
"""


LONG = " ".join(["Words fill the page and the narrator reads them aloud."] * 6)

DOCS = {
    "title.xhtml": xhtml("<h1>Tiny Book</h1><p>Ada Author</p>"),
    "ch1.xhtml": xhtml(f"<h1>Chapter One</h1><p>{LONG}</p><p>{LONG}</p>"),
    "ch2.xhtml": xhtml(f'<h1 id="top">Chapter Two</h1><p>{LONG}</p>'),
}

COVER_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16 + b"\xff\xd9"


def build_epub(path: Path, *, title: str = "Tiny Book") -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", CONTAINER_XML)
        zf.writestr("OEBPS/content.opf", CONTENT_OPF.replace("Tiny Book", title))
        zf.writestr("OEBPS/toc.ncx", TOC_NCX.replace("Tiny Book", title))
        zf.writestr("OEBPS/cover.jpg", COVER_BYTES)
        for name, content in DOCS.items():
            zf.writestr(f"OEBPS/{name}", content.replace("Tiny Book", title))
    return path


@pytest.fixture
def tiny_epub(tmp_path: Path) -> Path:
    return build_epub(tmp_path / "tiny.epub")


@pytest.fixture(autouse=True)
def _isolated_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No test may read or write the real ~/.cache/e2audiobook.
    monkeypatch.setenv("E2A_CACHE_DIR", str(tmp_path / "e2a-cache"))


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No test may read the real ~/.config/e2audiobook/config.toml; an empty
    # file behaves like "no config" and is inherited by spawned CLI runs.
    empty = tmp_path / "e2a-empty-config.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("E2A_CONFIG", str(empty))


@pytest.fixture(autouse=True)
def _no_legacy_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The real pre-rename dirs must not leak warnings into tests.
    monkeypatch.setattr(config, "_LEGACY_CONFIG_DIR", tmp_path / "legacy-config")
    monkeypatch.setattr(config, "_LEGACY_CACHE_DIR", tmp_path / "legacy-cache")
    # Nor may pre-rename env vars from the developer's shell override test dirs.
    for name in config.Settings.model_fields:
        monkeypatch.delenv(f"E2M_{name.upper()}", raising=False)


@pytest.fixture(scope="session", autouse=True)
def _nemo_normalizer(pytestconfig: pytest.Config) -> Iterator[None]:
    # One English NeMo normalizer per session, its compiled grammars kept in
    # pytest's cache dir across sessions. The env var reaches spawned CLI runs too.
    assert pytestconfig.cache is not None
    grammars = pytestconfig.cache.mkdir("nemo-grammars")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("E2A_NEMO_CACHE_DIR", str(grammars))
        nemo_normalizer("en")
        yield
