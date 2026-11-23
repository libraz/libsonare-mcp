from __future__ import annotations

import pytest

from libsonare_mcp.core import audio_io, cache, jobs, response
from libsonare_mcp.core.errors import ToolError

LIMITS = [
    (audio_io.MAX_SECONDS_ENV, audio_io.max_seconds, "0"),
    (audio_io.MAX_HEAVY_SECONDS_ENV, audio_io.max_heavy_seconds, "0"),
    (audio_io.MAX_OUTPUT_SAMPLES_ENV, audio_io.max_output_samples, "0"),
    (audio_io.FFMPEG_TIMEOUT_ENV, audio_io.ffmpeg_timeout, "0"),
    (response.MAX_CHARS_ENV, response.max_chars, "0"),
    (jobs.MAX_CONCURRENCY_ENV, jobs.max_concurrency, "0"),
    (cache.CACHE_MB_ENV, cache.cache_budget_bytes, "-1"),
]


@pytest.mark.parametrize(("env", "read", "below"), LIMITS)
@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-inf", ""])
def test_malformed_limit_is_refused_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, env: str, read, below: str, bad: str
) -> None:
    monkeypatch.setenv(env, bad)
    with pytest.raises(ToolError, match=env):
        read()


@pytest.mark.parametrize(("env", "read", "below"), LIMITS)
def test_limit_below_its_range_is_refused_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, env: str, read, below: str
) -> None:
    monkeypatch.setenv(env, below)
    with pytest.raises(ToolError, match=env):
        read()


def test_valid_limits_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(audio_io.MAX_SECONDS_ENV, "12.5")
    monkeypatch.setenv(jobs.MAX_CONCURRENCY_ENV, "3")
    monkeypatch.setenv(cache.CACHE_MB_ENV, "0")
    assert audio_io.max_seconds() == 12.5
    assert jobs.max_concurrency() == 3
    assert cache.cache_budget_bytes() == 0
