"""Core data model shared by every stage of the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt


class ParagraphKind(StrEnum):
    HEADING = "heading"
    BODY = "body"
    TABLE_ROW = "row"


@dataclass(frozen=True, slots=True)
class Paragraph:
    text: str
    kind: ParagraphKind


@dataclass(frozen=True, slots=True)
class Chapter:
    title: str
    paragraphs: tuple[Paragraph, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Book:
    title: str
    author: str | None
    cover: bytes | None
    cover_mime: str | None
    chapters: tuple[Chapter, ...]
    source_sha256: str


@dataclass(frozen=True, slots=True)
class Sentence:
    text: str
    gap_after: float
    chapter_index: int


@dataclass(frozen=True, slots=True)
class AudioClip:
    samples: npt.NDArray[np.float32]  # mono, shape (n,)
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def file_sha256(path: Path) -> str:
    """Hex digest of the book file; ``Book.source_sha256`` keys its work dir."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
