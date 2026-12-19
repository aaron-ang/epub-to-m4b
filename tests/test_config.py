from __future__ import annotations

from pathlib import Path

import pytest

from e2audiobook import config
from e2audiobook.config import (
    DEFAULT_CONFIG_PATH,
    AppConfig,
    ConfigError,
    check_env,
    legacy_warnings,
    load_config,
    resolve_cache_dir,
    resolve_config_path,
)
from e2audiobook.tts.deepgram import DeepgramConfig
from e2audiobook.tts.elevenlabs import ElevenLabsConfig
from e2audiobook.tts.openai_compat import OpenAIConfig


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_config_missing_default_path_yields_no_breeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not explicitly requested (no --config, no E2A_CONFIG) - a missing file
    # at the default location just means "no config", not an error.
    monkeypatch.delenv("E2A_CONFIG", raising=False)
    monkeypatch.setattr("e2audiobook.config.DEFAULT_CONFIG_PATH", tmp_path / "nope.toml")
    assert load_config(None) == AppConfig(breeze=None)


def test_load_config_explicit_path_via_env_var_missing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("E2A_CONFIG", str(tmp_path / "nope.toml"))
    with pytest.raises(ConfigError, match="not found"):
        load_config(None)


def test_load_config_no_engine_table_yields_no_engines(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "# nothing configured\n")
    assert load_config(path) == AppConfig()


def test_load_config_unknown_top_level_table_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[unrelated]\nkey = 1\n")
    with pytest.raises(ConfigError, match=r"config file: unknown key\(s\): unrelated"):
        load_config(path)


def test_load_config_unknown_engine_table_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[engine.breze]\ncommand = ['x']\n")
    with pytest.raises(ConfigError, match=r"\[engine\]: unknown key\(s\): breze"):
        load_config(path)


def test_load_config_engine_not_a_table_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "engine = 1\n")
    with pytest.raises(ConfigError, match=r"\[engine\]: Input should be"):
        load_config(path)


def test_load_config_names_every_table_with_unknown_keys(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        "[engine.openai]\nbase_url = 'u'\nvoice = 'v'\nfoo = 1\n[engine.deepgram]\nbar = 2\n",
    )
    with pytest.raises(
        ConfigError,
        match=(
            r"\[engine\.openai\]: unknown key\(s\): foo; "
            r"\[engine\.deepgram\]: unknown key\(s\): bar"
        ),
    ):
        load_config(path)


def test_load_config_rejects_cache_dir_key(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[engine.breeze]\ncommand = ['x']\ncache_dir = '/x'\n")
    with pytest.raises(ConfigError, match=r"\[engine\.breeze\]: cache_dir is not a config key"):
        load_config(path)


def test_load_config_merges_breeze_table_over_defaults(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.breeze]
        command = ["uv", "run", "breeze-infer-api"]
        port = 9999
        """,
    )
    config = load_config(path, cache_dir=tmp_path / "cache")
    assert config.breeze is not None
    assert config.breeze.command == ("uv", "run", "breeze-infer-api")
    assert config.breeze.port == 9999
    # Not present in TOML - falls back to BreezeConfig's own field defaults.
    assert config.breeze.cfg_scale == 4.0
    assert config.breeze.seed == 42
    assert config.breeze.batch_size == 64
    assert config.breeze.cache_dir == tmp_path / "cache"


def test_load_config_breeze_table_missing_command_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.breeze]
        port = 9999
        """,
    )
    with pytest.raises(ConfigError, match="command"):
        load_config(path)


def test_load_config_breeze_table_missing_entirely_is_not_an_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "")
    assert load_config(path).breeze is None


def test_load_config_unknown_breeze_key_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.breeze]
        command = ["cmd"]
        bogus = 1
        """,
    )
    with pytest.raises(ConfigError, match="bogus"):
        load_config(path)


def test_load_config_merges_drama_table_over_defaults(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.drama]
        command = ["vllm", "serve", "fishaudio/drama-3", "--omni"]
        reference_audio = "~/voice.wav"
        reference_text = "Hello there."
        batch_size = 32
        """,
    )
    config = load_config(path, cache_dir=tmp_path / "cache")
    assert config.drama is not None
    assert config.drama.command == ("vllm", "serve", "fishaudio/drama-3", "--omni")
    assert config.drama.reference_audio == Path("~/voice.wav").expanduser()
    assert config.drama.reference_text == "Hello there."
    assert config.drama.batch_size == 32
    assert config.drama.model == "fishaudio/drama-3"
    assert config.drama.port == 8091
    assert config.drama.cache_dir == tmp_path / "cache"


def test_load_config_drama_table_missing_reference_voice_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.drama]
        command = ["vllm"]
        """,
    )
    with pytest.raises(ConfigError, match="reference_audio, reference_text"):
        load_config(path)


def test_load_config_drama_empty_command_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.drama]
        command = []
        reference_audio = "voice.wav"
        reference_text = "Hello."
        """,
    )
    with pytest.raises(
        ConfigError, match=r"\[engine\.drama\]\.command: Tuple should have at least 1 item"
    ):
        load_config(path)


def test_load_config_explicit_missing_path_raises(tmp_path: Path) -> None:
    missing = tmp_path / "definitely-not-here.toml"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing)


def test_load_config_invalid_toml_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "not valid toml [[[")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)


def test_resolve_config_path_cli_beats_env_beats_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_path = tmp_path / "cli.toml"
    env_path = tmp_path / "env.toml"

    monkeypatch.delenv("E2A_CONFIG", raising=False)
    assert resolve_config_path(None) == DEFAULT_CONFIG_PATH

    monkeypatch.setenv("E2A_CONFIG", str(env_path))
    assert resolve_config_path(None) == env_path

    assert resolve_config_path(cli_path) == cli_path


def test_load_config_parses_openai_table(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.openai]
        base_url = "http://localhost:8880"
        model = "kokoro"
        voice = "af_heart"
        speed = 1.1
        api_key_env = "KOKORO_KEY"
        """,
    )
    assert load_config(path).openai == OpenAIConfig(
        base_url="http://localhost:8880",
        model="kokoro",
        voice="af_heart",
        speed=1.1,
        api_key_env="KOKORO_KEY",
    )


def test_load_config_parses_elevenlabs_table_with_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", '[engine.elevenlabs]\nvoice_id = "abc"\n')
    assert load_config(path).elevenlabs == ElevenLabsConfig(voice_id="abc")


def test_load_config_parses_deepgram_table(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", '[engine.deepgram]\nmodel = "aura-2-orion-en"\n')
    assert load_config(path).deepgram == DeepgramConfig(model="aura-2-orion-en")


def test_load_config_empty_deepgram_table_still_yields_a_config(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[engine.deepgram]\n")
    assert load_config(path).deepgram == DeepgramConfig()


def test_load_config_no_api_tables_yields_none_for_each(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path / "config.toml", ""))
    assert (config.openai, config.elevenlabs, config.deepgram) == (None, None, None)


@pytest.mark.parametrize(
    ("section", "body"),
    [
        ("openai", 'base_url = "x"\nmodel = "m"\nvoice = "v"\nbogus = 1'),
        ("elevenlabs", 'voice_id = "v"\nbogus = 1'),
        ("deepgram", "bogus = 1"),
    ],
)
def test_load_config_unknown_key_names_the_section(tmp_path: Path, section: str, body: str) -> None:
    path = _write(tmp_path / "config.toml", f"[engine.{section}]\n{body}\n")
    with pytest.raises(ConfigError, match=rf"\[engine\.{section}\]: unknown key\(s\): bogus"):
        load_config(path)


def test_load_config_openai_missing_required_keys_lists_them(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", '[engine.openai]\nmodel = "m"\n')
    with pytest.raises(ConfigError, match=r"\[engine\.openai\].*base_url, voice"):
        load_config(path)


def test_load_config_elevenlabs_missing_voice_id_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[engine.elevenlabs]\n")
    with pytest.raises(ConfigError, match=r"\[engine\.elevenlabs\].*voice_id"):
        load_config(path)


def _breeze_toml(tmp_path: Path, extra_line: str) -> Path:
    return _write(
        tmp_path / "config.toml",
        f"""
        [engine.breeze]
        command = ["uv", "run", "breeze-infer-api"]
        {extra_line}
        """,
    )


def test_load_config_breeze_port_string_raises(tmp_path: Path) -> None:
    path = _breeze_toml(tmp_path, 'port = "abc"')
    with pytest.raises(
        ConfigError, match=r"\[engine\.breeze\]\.port: Input should be a valid integer \(got str\)"
    ):
        load_config(path, cache_dir=tmp_path / "cache")


def test_load_config_breeze_cfg_scale_int_accepted_for_float(tmp_path: Path) -> None:
    path = _breeze_toml(tmp_path, "cfg_scale = 4")
    config = load_config(path, cache_dir=tmp_path / "cache")
    assert config.breeze is not None
    assert type(config.breeze.cfg_scale) is float
    assert config.breeze.cfg_scale == 4.0


def test_load_config_breeze_cfg_scale_bool_raises(tmp_path: Path) -> None:
    path = _breeze_toml(tmp_path, "cfg_scale = true")
    with pytest.raises(
        ConfigError,
        match=r"\[engine\.breeze\]\.cfg_scale: Input should be a valid number \(got bool\)",
    ):
        load_config(path, cache_dir=tmp_path / "cache")


def test_load_config_breeze_command_non_string_item_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.breeze]
        command = ["uv", 3]
        """,
    )
    with pytest.raises(ConfigError, match=r"\[engine\.breeze\]\.command"):
        load_config(path, cache_dir=tmp_path / "cache")


def test_load_config_openai_speed_string_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "config.toml",
        """
        [engine.openai]
        base_url = "http://localhost:8880"
        model = "kokoro"
        voice = "af_heart"
        speed = "fast"
        """,
    )
    with pytest.raises(
        ConfigError, match=r"\[engine\.openai\]\.speed: Input should be a valid number \(got str\)"
    ):
        load_config(path)


def test_load_config_elevenlabs_voice_id_int_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[engine.elevenlabs]\nvoice_id = 12\n")
    with pytest.raises(
        ConfigError,
        match=r"\[engine\.elevenlabs\]\.voice_id: Input should be a valid string \(got int\)",
    ):
        load_config(path)


def test_legacy_env_names_still_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("E2A_CACHE_DIR")
    monkeypatch.setenv("E2M_CACHE_DIR", str(tmp_path / "old"))
    assert resolve_cache_dir() == tmp_path / "old"
    monkeypatch.setenv("E2A_CACHE_DIR", str(tmp_path / "new"))
    assert resolve_cache_dir() == tmp_path / "new"  # the current name wins


def test_check_env_rejects_unknown_prefixed_names(monkeypatch: pytest.MonkeyPatch) -> None:
    check_env()  # conftest sets only known names
    monkeypatch.setenv("E2A_CACHE", "/typo")
    monkeypatch.setenv("E2M_CACHE_DIR", "/old")  # other prefixes are not ours
    with pytest.raises(ConfigError, match=r"unknown environment variable\(s\) E2A_CACHE; known"):
        check_env()


def test_legacy_cache_dir_names_the_cache_dir_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = tmp_path / "epub-to-m4b", tmp_path / "e2a-cache"  # E2A_CACHE_DIR (conftest)
    old.mkdir()
    monkeypatch.setattr(config, "_LEGACY_CACHE_DIR", old)
    assert legacy_warnings() == [f"{old} is no longer read; move it to {new}"]

    new.mkdir()  # a run created the new dir: mv would nest the old one inside it
    assert legacy_warnings() == [f"{old} is no longer read; merge its contents into {new}"]

    old.rmdir()
    assert legacy_warnings() == []


def test_legacy_cache_dir_quiet_while_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "epub-to-m4b"
    old.mkdir()
    monkeypatch.setattr(config, "_LEGACY_CACHE_DIR", old)
    monkeypatch.setenv("E2A_CACHE_DIR", str(old))
    assert legacy_warnings() == []


def test_legacy_config_dir_quiet_while_config_is_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "epub-to-m4b"
    old.mkdir()
    monkeypatch.setattr(config, "_LEGACY_CONFIG_DIR", old)
    assert legacy_warnings(old / "config.toml") == []
    assert legacy_warnings() == [
        f"{old} is no longer read; merge its contents into {tmp_path}"  # E2A_CONFIG's dir
    ]
