"""Pydantic bases for data that crosses into the tool from outside.

Config TOML and the JSON local servers and our own cache files send back are
validated against these; in-memory domain types (``book.py``) stay plain
dataclasses. Both bases are strict: no ``"4"`` for an int, no ``true`` for a
number. The one coercion kept is int -> float, since TOML and JSON write
``4`` for a float without ``.0``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    model_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError

# Validation context key carrying the tool's cache dir into SidecarConfig.
CACHE_DIR_CONTEXT = "cache_dir"


class ConfigModel(BaseModel):
    """A config table: unknown keys are errors, so a typo never goes unread."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class SidecarConfig(ConfigModel):
    """A sidecar engine's config, which also needs the tool's own cache dir
    for the server log and engine state. Validated with ``CACHE_DIR_CONTEXT``
    in the context (as ``config.load_config`` does), ``cache_dir`` comes from
    there and the config file may not set it."""

    cache_dir: Path

    @model_validator(mode="before")
    @classmethod
    def _inject_cache_dir(cls, data: object, info: ValidationInfo) -> object:
        cache_dir = (info.context or {}).get(CACHE_DIR_CONTEXT)
        if cache_dir is None or not isinstance(data, dict):
            return data

        if CACHE_DIR_CONTEXT in data:
            raise PydanticCustomError(
                "injected_key", "cache_dir is not a config key; set E2A_CACHE_DIR instead"
            )

        return {**data, CACHE_DIR_CONTEXT: cache_dir}


class ResponseModel(BaseModel):
    """A server or cache JSON body: fields we don't read are ignored, so a
    newer server adding one is not a wrong server."""

    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)


# A TOML string naming a file; ``~`` expanded. Lax so a str becomes a Path.
UserPath = Annotated[Path, Field(strict=False), AfterValidator(Path.expanduser)]
# A server command line: a non-empty array of strings. Lax so a TOML array
# (a list) becomes a tuple; the strings themselves stay strict.
Command = Annotated[tuple[str, ...], Field(strict=False, min_length=1)]


def valid_items[M: BaseModel](model: type[M], value: object) -> object:
    """A before-validator body for a list field: keep the entries that
    validate as ``model`` and drop the rest, so one malformed entry in a
    server's list doesn't hide the good ones. A non-list is passed through
    for the field's own validation to reject."""
    if not isinstance(value, list):
        return value

    kept: list[M] = []
    for item in value:
        with contextlib.suppress(ValidationError):
            kept.append(model.model_validate(item))
    return kept


def error_key(error: ErrorDetails) -> str:
    """Dotted path of the offending field, e.g. ``command.1``."""
    return ".".join(str(part) for part in error["loc"])


def describe(exc: ValidationError) -> str:
    """Each bad field with the value received, for a wrong-server message."""
    parts = []
    for error in exc.errors():
        key = error_key(error)
        if not key:  # not JSON, or not a JSON object
            parts.append(error["msg"])
        elif error["type"] == "missing":
            parts.append(f"{key} missing")
        else:
            parts.append(f"{key}={error['input']!r}")
    return ", ".join(parts)
