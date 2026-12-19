from __future__ import annotations

import pytest

from e2audiobook.audio.ffmpeg import FFmpegError, FFmpegNotFoundError
from e2audiobook.config import ConfigError
from e2audiobook.errors import E2AudiobookError
from e2audiobook.synth.orchestrator import SynthesisError
from e2audiobook.tts.http import TTSError
from e2audiobook.tts.sidecar import SidecarError


@pytest.mark.parametrize(
    "error_type",
    [ConfigError, TTSError, FFmpegNotFoundError, FFmpegError, SidecarError, SynthesisError],
)
def test_concrete_errors_share_user_facing_base(error_type: type[Exception]) -> None:
    assert isinstance(error_type("x"), E2AudiobookError)
