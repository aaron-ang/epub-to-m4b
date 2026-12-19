"""App configuration: environment, the optional TOML file, and CLI flags.

``Settings`` reads the ``E2A_*`` environment variables (the pre-rename
``E2M_*`` names still work; ``E2A_*`` wins). Resolution order for *which*
config file to read (first match wins):

1. an explicit ``--config`` path passed on the CLI
2. the ``E2A_CONFIG`` environment variable
3. ``~/.config/e2audiobook/config.toml`` (fine if it doesn't exist)

The whole file is validated as one model tree: ``_ConfigFile`` holds the
``[engine]`` table, ``AppConfig`` one optional field per engine, and each
engine its own ``schema.ConfigModel``. Unknown tables or keys, missing
required keys, and values of the wrong TOML type all raise ``ConfigError``
naming the table and key, rather than letting a pydantic traceback reach the
user. The sidecar engines' ``cache_dir`` comes from the validation context,
never from the file.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import AliasChoices, Field, ValidationError
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict

from e2audiobook.errors import E2AudiobookError
from e2audiobook.schema import CACHE_DIR_CONTEXT, ConfigModel, UserPath
from e2audiobook.tts.breeze import BreezeConfig
from e2audiobook.tts.deepgram import DeepgramConfig
from e2audiobook.tts.drama import DramaConfig
from e2audiobook.tts.elevenlabs import ElevenLabsConfig
from e2audiobook.tts.openai_compat import OpenAIConfig

DEFAULT_CONFIG_PATH = Path("~/.config/e2audiobook/config.toml").expanduser()
# Not read from TOML (it's not a per-engine tuning knob, it's where *this*
# tool keeps its own state) - matches the resume cache layout documented in
# AGENTS.md: ~/.cache/e2audiobook/clips/... . BreezeEngine
# additionally keeps its spawned server's log and reference-voice wav under
# here (cache_dir / "breeze").
DEFAULT_CACHE_DIR = Path("~/.cache/e2audiobook").expanduser()
# Every env var this tool reads carries _ENV_PREFIX; check_env() rejects any
# other name with it, so a misspelt override fails instead of being ignored.
_ENV_PREFIX = "E2A_"
# The prefix before the rename to e2audiobook, still read so existing
# environments keep working. Never checked: other tools may own it.
_LEGACY_ENV_PREFIX = "E2M_"
# Dirs from before the rename to e2audiobook. Nothing reads them;
# legacy_warnings() names them so an old clip cache isn't abandoned silently
# and its clips synthesized, and paid for, a second time.
_LEGACY_CONFIG_DIR = Path("~/.config/epub-to-m4b").expanduser()
_LEGACY_CACHE_DIR = Path("~/.cache/epub-to-m4b").expanduser()
_MISSING_HINTS = {
    "breeze": (
        " - breeze ships no default command, so it must be fully configured before "
        "it can be selected with --engine breeze"
    ),
    "drama": (
        " - drama needs the server command and the reference voice to clone "
        "before it can be selected with --engine drama"
    ),
}


def _env(name: str) -> AliasChoices:
    """Field ``name``'s env var under the current prefix, then the legacy one."""
    return AliasChoices(f"{_ENV_PREFIX}{name.upper()}", f"{_LEGACY_ENV_PREFIX}{name.upper()}")


class Settings(BaseSettings):
    """The environment variables this tool reads. An empty one counts as unset."""

    model_config = SettingsConfigDict(env_ignore_empty=True, frozen=True)

    # Config file read when no --config is given.
    config: UserPath | None = Field(default=None, validation_alias=_env("config"))
    # Replaces DEFAULT_CACHE_DIR: clips, NeMo grammars and sidecar logs.
    cache_dir: UserPath | None = Field(default=None, validation_alias=_env("cache_dir"))
    # Replaces <cache_dir>/nemo, so separate runs can share compiled grammars
    # while keeping their clip caches apart. Read by text/normalize.py.
    nemo_cache_dir: UserPath | None = Field(default=None, validation_alias=_env("nemo_cache_dir"))


def _known_env_vars() -> list[str]:
    return [f"{_ENV_PREFIX}{name.upper()}" for name in Settings.model_fields]


class ConfigError(E2AudiobookError):
    """A user-facing config problem: bad path, malformed TOML, missing keys."""


class AppConfig(ConfigModel):
    """The ``[engine]`` table: one optional field per pluggable engine.

    ``None`` means "no ``[engine.<name>]`` table was configured" - engines
    with no required fields (silence/tone/deepgram) don't need one; engines
    that do (breeze/openai/elevenlabs) raise ``ConfigError`` from their
    registry factory instead of a confusing attribute/type error deeper in
    the engine.
    """

    breeze: BreezeConfig | None = None
    drama: DramaConfig | None = None
    openai: OpenAIConfig | None = None
    elevenlabs: ElevenLabsConfig | None = None
    deepgram: DeepgramConfig | None = None


class _ConfigFile(ConfigModel):
    """The whole TOML file; ``[engine]`` is its only table."""

    engine: AppConfig = AppConfig()


def resolve_config_path(cli_path: Path | None) -> Path:
    """CLI flag > ``E2A_CONFIG`` env var > default path, in that order."""
    if cli_path is not None:
        return cli_path.expanduser()

    return Settings().config or DEFAULT_CONFIG_PATH


def resolve_cache_dir() -> Path:
    """``E2A_CACHE_DIR`` env var override of ``DEFAULT_CACHE_DIR`` - lets the
    resume clip cache live somewhere other than ``~/.cache/e2audiobook``
    without a config file, same override precedent as ``E2A_CONFIG``. Handy
    for tests that must not touch a real user cache, and for anyone who
    wants the cache on a different disk.
    """
    return Settings().cache_dir or DEFAULT_CACHE_DIR


def check_env() -> None:
    """Raise ``ConfigError`` naming every set ``E2A_*`` env var this tool
    doesn't read."""
    known = _known_env_vars()
    unknown = sorted(n for n in os.environ if n.startswith(_ENV_PREFIX) and n not in known)
    if unknown:
        raise ConfigError(
            f"unknown environment variable(s) {', '.join(unknown)}; known: {', '.join(known)}"
        )


def legacy_warnings(config_path: Path | None = None) -> list[str]:
    """One line per pre-rename dir still present, whether or not its
    replacement exists, since the first run creates the new cache dir. A dir
    stays quiet only while it is (or holds) the dir actually read. Empty once
    the old dirs are gone."""
    lines: list[str] = []
    targets = {
        _LEGACY_CONFIG_DIR: resolve_config_path(config_path).parent,
        _LEGACY_CACHE_DIR: resolve_cache_dir(),
    }
    for old, new in targets.items():
        if not old.is_dir() or new.resolve().is_relative_to(old.resolve()):
            continue
        # mv onto an existing dir nests the old one inside it, still unread.
        fix = f"merge its contents into {new}" if new.exists() else f"move it to {new}"
        lines.append(f"{old} is no longer read; {fix}")
    return lines


def _load_toml(path: Path, *, explicit: bool) -> dict[str, object]:
    if not path.exists():
        if explicit:
            raise ConfigError(f"config file not found: {path}")

        return {}

    try:
        with path.open("rb") as toml_file:
            return tomllib.load(toml_file)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc


def _split_loc(error: ErrorDetails) -> tuple[str, str]:
    """An error's TOML table (``engine.breeze``; empty for the top level) and
    its dotted key within that table (``command.1``; empty for the table)."""
    loc = [str(part) for part in error["loc"]]
    if loc[:1] != ["engine"]:
        return "", ".".join(loc)

    if len(loc) > 1 and loc[1] in AppConfig.model_fields:
        return f"engine.{loc[1]}", ".".join(loc[2:])

    return "engine", ".".join(loc[1:])


def _label(table: str) -> str:
    return f"[{table}]" if table else "config file"


def _config_error(exc: ValidationError) -> ConfigError:
    """One ``ConfigError`` for the file's validation errors: unknown keys
    first, then missing required keys, else every bad value with pydantic's
    reason. Each names its table, so problems in several tables all show."""
    errors = [(*_split_loc(e), e) for e in exc.errors()]
    unknown: dict[str, list[str]] = {}
    missing: dict[str, list[str]] = {}
    for table, key, error in errors:
        if error["type"] == "extra_forbidden":
            unknown.setdefault(table, []).append(key)
        elif error["type"] == "missing":
            missing.setdefault(table, []).append(key)
    if unknown:
        return ConfigError(
            "; ".join(f"{_label(t)}: unknown key(s): {', '.join(k)}" for t, k in unknown.items())
        )

    if missing:
        return ConfigError(
            "; ".join(
                f"{_label(t)} is missing required key(s): {', '.join(k)}"
                f"{_MISSING_HINTS.get(t.removeprefix('engine.'), '')}"
                for t, k in missing.items()
            )
        )

    return ConfigError(
        "; ".join(
            f"{_label(table)}.{key}: {error['msg']} (got {type(error['input']).__name__})"
            if key
            else f"{_label(table)}: {error['msg']}"
            for table, key, error in errors
        )
    )


def load_config(cli_path: Path | None, *, cache_dir: Path = DEFAULT_CACHE_DIR) -> AppConfig:
    """Read the resolved config file (if any) and validate it as a whole.

    A missing env/default-resolved path just means "no config" (every engine
    field stays ``None`` - fine, silence/tone don't need one). An explicit
    ``--config`` path (or ``E2A_CONFIG``) that doesn't exist, malformed TOML,
    or an unknown table, an unknown or missing key, or a wrongly typed value
    are all ``ConfigError``. A present-but-empty table still yields that
    engine's all-defaults config.
    """
    explicit = cli_path is not None or Settings().config is not None
    data = _load_toml(resolve_config_path(cli_path), explicit=explicit)
    try:
        return _ConfigFile.model_validate(data, context={CACHE_DIR_CONTEXT: cache_dir}).engine
    except ValidationError as exc:
        raise _config_error(exc) from None
