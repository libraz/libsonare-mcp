from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from libsonare_mcp.core import audio_io, audio_write, cache
from libsonare_mcp.core.audio_io import AudioInfo
from libsonare_mcp.core.audio_write import AudioWriteArgs, MultiAudioWriteArgs
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.timefmt import TimeRange

SR = 48000


@pytest.fixture(autouse=True)
def fresh_cache():
    cache.reset()
    yield
    cache.reset()


def stereo(seconds: float = 1.0, sr: int = SR) -> np.ndarray:
    """Left 440 Hz at 0.5, right 660 Hz at 0.25: distinguishable channels."""
    t = np.arange(int(sr * seconds)) / sr
    return np.stack([0.5 * np.sin(2 * np.pi * 440 * t), 0.25 * np.sin(2 * np.pi * 660 * t)]).astype(
        np.float32
    )


def write(path: Path, data: np.ndarray, sr: int = SR, **kwargs: Any) -> Path:
    sf.write(path, np.ascontiguousarray(data.T), sr, **kwargs)
    return path


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def args(**kwargs: Any) -> AudioWriteArgs:
    """Validate like the server does (JSON mode, strict)."""
    import json

    return AudioWriteArgs.model_validate_json(json.dumps(kwargs))


# --- routing --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("head", "suffix", "expected"),
    [
        (b"RIFF\0\0\0\0WAVEfmt ", ".mp3", "wav"),
        (b"RF64\0\0\0\0WAVE", ".bin", "wav"),
        (b"fLaC\0\0\0\x22", ".wav", "flac"),
        (b"OggS" + b"\0" * 24 + b"OpusHead", ".ogg", "opus"),
        (b"OggS" + b"\0" * 24 + b"\x01vorbis", ".opus", "ogg"),
        (b"FORM\0\0\0\0AIFF", ".wav", "aiff"),
        (b"FORM\0\0\0\0AIFC", ".x", "aiff"),
        (b"ID3\x04\0\0", ".wav", "mp3"),
        (b"\xff\xfb\x90\x00", ".dat", "mp3"),
        (b"\xff\xf1\x50\x80", ".aac", "aac"),  # ADTS sync is not MP3
        (b"\0\0\0\x20ftypM4A ", ".bin", "m4a"),
        (b"junkjunkjunk", ".WMA", "wma"),
        (b"junkjunkjunk", ".mp3", "mp3"),
        (b"junkjunkjunk", "", "unknown"),
    ],
)
def test_sniff_format(head: bytes, suffix: str, expected: str) -> None:
    assert audio_io.sniff_format(head, suffix) == expected


@pytest.mark.parametrize(
    ("fmt", "route"),
    [
        ("wav", "libsonare"),
        ("mp3", "libsonare"),
        ("flac", "soundfile"),
        ("ogg", "soundfile"),
        ("opus", "soundfile"),
        ("aiff", "soundfile"),
        ("m4a", "ffmpeg"),
        ("wma", "ffmpeg"),
    ],
)
def test_decode_route(fmt: str, route: str) -> None:
    assert audio_io.decode_route(fmt) == route


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for name in ("_decode_libsonare", "_decode_soundfile", "_decode_ffmpeg"):
        real = getattr(audio_io, name)

        def spy(tool: str, path: Path, _real=real, _name=name) -> tuple[np.ndarray, int]:
            calls.append(_name.removeprefix("_decode_"))
            return _real(tool, path)

        monkeypatch.setattr(audio_io, name, spy)
    return calls


@pytest.mark.parametrize(
    ("name", "kwargs", "route", "fmt"),
    [
        ("a.wav", {"subtype": "PCM_24"}, "libsonare", "wav"),
        ("a.mp3", {"format": "MP3"}, "libsonare", "mp3"),
        ("a.flac", {"subtype": "PCM_16"}, "soundfile", "flac"),
        ("a.ogg", {"format": "OGG", "subtype": "VORBIS"}, "soundfile", "ogg"),
        ("a.opus", {"format": "OGG", "subtype": "OPUS"}, "soundfile", "opus"),
        ("a.aiff", {"subtype": "PCM_24"}, "soundfile", "aiff"),
        # Content wins over a misleading extension.
        ("flac_named.wav", {"format": "FLAC", "subtype": "PCM_16"}, "soundfile", "flac"),
        ("wav_named.flac", {"format": "WAV", "subtype": "FLOAT"}, "libsonare", "wav"),
    ],
)
def test_load_routes_and_keeps_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, kwargs: Any, route: str, fmt: str
) -> None:
    calls = _spy(monkeypatch)
    src = stereo()
    path = write(tmp_path / name, src, **kwargs)
    buf = audio_io.load_audio("audio_info", str(path))
    assert calls == [route]
    assert buf.info.format == fmt and buf.info.route == route
    assert buf.channels.dtype == np.float32 and buf.n_channels == 2
    assert buf.sample_rate == SR
    assert abs(buf.duration - 1.0) < 0.1
    # Channel order and levels survive every codec.
    mid = slice(SR // 4, SR // 2)
    assert rms(buf.channels[0, mid]) == pytest.approx(rms(src[0, mid]), rel=0.1)
    assert rms(buf.channels[1, mid]) == pytest.approx(rms(src[1, mid]), rel=0.1)


def test_unknown_format_goes_to_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []

    def fake(tool: str, path: Path) -> tuple[np.ndarray, int]:
        seen.append(path)
        return stereo(0.5), SR

    monkeypatch.setattr(audio_io, "_decode_ffmpeg", fake)
    path = tmp_path / "a.m4a"
    path.write_bytes(b"\0\0\0\x20ftypM4A " + b"\0" * 64)
    buf = audio_io.load_audio("t", str(path))
    assert seen == [path] and buf.info.format == "m4a" and buf.info.route == "ffmpeg"


def test_ffmpeg_decode_stops_shortly_after_the_input_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(audio_io.MAX_SECONDS_ENV, "30")
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, b"", b"stop")

    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(audio_io.subprocess, "run", fake_run)
    path = tmp_path / "a.wma"
    path.write_bytes(b"x" * 64)
    with pytest.raises(ToolError, match="ffmpeg failed"):
        audio_io.load_audio("t", str(path))
    cmd = seen[0]
    limit = float(cmd[cmd.index("-t") + 1])
    assert 30 < limit <= 31 and cmd.index("-t") < cmd.index("-f")


def test_ffmpeg_absent_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: None)
    path = tmp_path / "a.m4a"
    path.write_bytes(b"\0\0\0\x20ftypM4A " + b"\0" * 64)
    with pytest.raises(ToolError, match=r"Install ffmpeg, or convert the file to WAV or FLAC"):
        audio_io.load_audio("audio_info", str(path))


M4A_PLAN = audio_write.WritePlan("m4a", SR, 2, None, None, {})


def test_m4a_write_without_ffmpeg_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: None)
    with pytest.raises(ToolError, match=r"not on PATH\. Install ffmpeg, or choose another format"):
        audio_write.encode("audio_edit", tmp_path / "a.m4a", stereo(), M4A_PLAN)


def test_m4a_write_timeout_names_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(cmd: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(audio_io.subprocess, "run", slow)
    monkeypatch.setenv(audio_io.FFMPEG_TIMEOUT_ENV, "7")
    with pytest.raises(ToolError, match=r"within 7 s\. Choose another format, or raise SONARE_MCP"):
        audio_write.encode("audio_edit", tmp_path / "a.m4a", stereo(), M4A_PLAN)


@pytest.mark.skipif(audio_io.ffmpeg_path() is None, reason="ffmpeg not installed")
def test_m4a_round_trip_through_ffmpeg(tmp_path: Path) -> None:
    src = write(tmp_path / "in.wav", stereo(), subtype="PCM_24")
    buf = audio_io.load_audio("t", str(src))
    entry = audio_write.write_audio_output(
        "audio_edit", args(format="m4a"), buf.channels, SR, source=buf.info, stem="in", tag="edit"
    )
    assert entry["format"] == "m4a" and entry["path"].endswith(".m4a")
    back = audio_io.load_audio("t", entry["path"])
    assert back.info.route == "ffmpeg" and back.n_channels == 2
    assert back.duration == pytest.approx(1.0, abs=0.1)


# --- input boundaries -----------------------------------------------------------------------


def test_missing_empty_and_corrupt_files(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="no such file"):
        audio_io.load_audio("audio_info", str(tmp_path / "missing.wav"))
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ToolError, match=r"cannot read .*empty \(0 bytes\)"):
        audio_io.load_audio("audio_info", str(empty))
    for name, data in [
        ("bad.wav", b"RIFF\0\0\0\0WAVEjunkjunk"),
        ("bad.mp3", b"ID3" + b"\0" * 200),
        ("bad.flac", b"fLaC" + b"\0" * 40),
    ]:
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ToolError, match="cannot read"):
            audio_io.load_audio("audio_info", str(path))


@pytest.mark.parametrize("sr", [4000, 7999])
def test_sample_rate_below_minimum(tmp_path: Path, sr: int) -> None:
    path = write(tmp_path / "low.wav", stereo(0.5, sr), sr, subtype="PCM_16")
    with pytest.raises(ToolError, match=f"sample rate {sr} Hz; supported rates are 8000..384000"):
        audio_io.load_audio("t", str(path))


def test_sample_rate_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ok = write(tmp_path / "ok.wav", stereo(0.1, 8000), 8000, subtype="PCM_16")
    assert audio_io.load_audio("t", str(ok)).sample_rate == 8000
    monkeypatch.setattr(
        audio_io, "_decode_libsonare", lambda tool, path: (stereo(0.01), 384001, {})
    )
    high = write(tmp_path / "high.wav", stereo(0.1), subtype="PCM_16")
    with pytest.raises(ToolError, match="384001 Hz"):
        audio_io.load_audio("t", str(high))


def test_length_and_size_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path / "a.wav", stereo(1.0), subtype="PCM_16")
    monkeypatch.setenv(audio_io.MAX_SECONDS_ENV, "0.5")
    with pytest.raises(ToolError, match=r"1\.0 s long, over the 0\.5 s input limit"):
        audio_io.load_audio("t", str(path))
    monkeypatch.delenv(audio_io.MAX_SECONDS_ENV)
    monkeypatch.setattr(audio_io, "MAX_FILE_BYTES", 2**20 // 10)
    with pytest.raises(ToolError, match=r"MiB, over the 0\.1 MiB input limit"):
        audio_io.load_audio("t", str(path))


def test_heavy_limit_and_channel_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buf = audio_io.load_audio("t", str(write(tmp_path / "a.wav", stereo(1.0), subtype="FLOAT")))
    audio_io.check_heavy("audio_separate", buf)
    monkeypatch.setenv(audio_io.MAX_HEAVY_SECONDS_ENV, "0.5")
    with pytest.raises(ToolError, match=r"audio_separate: .* at most 0.5 s. Pass a 'range'"):
        audio_io.check_heavy("audio_separate", buf)
    audio_io.require_channels("t", buf)
    quad = write(tmp_path / "quad.flac", np.vstack([stereo(0.2), stereo(0.2)]), subtype="PCM_16")
    qbuf = audio_io.load_audio("t", str(quad))
    assert qbuf.n_channels == 4
    with pytest.raises(ToolError, match=r"4 channels.*audio_edit.*\"channels\""):
        audio_io.require_channels("audio_process", qbuf)
    audio_io.require_channels("audio_repair", qbuf, allow_multichannel=True)


def test_cache_reuses_decode_until_file_changes(tmp_path: Path) -> None:
    path = write(tmp_path / "a.wav", stereo(0.2), subtype="PCM_16")
    first = audio_io.load_audio("t", str(path))
    assert audio_io.load_audio("t", str(path)) is first
    assert not first.channels.flags.writeable
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    second = audio_io.load_audio("t", str(path))
    assert second is not first and second.key != first.key


def test_slice_starting_within_half_a_sample_of_the_end_keeps_the_last_sample(
    tmp_path: Path,
) -> None:
    buf = audio_io.load_audio("t", str(write(tmp_path / "a.wav", stereo(1.0), subtype="FLOAT")))
    start = 1.0 - 0.3 / SR
    part = audio_io.slice_range("t", buf, TimeRange(start_sec=start, end_sec=2.0))
    assert part.frames == 1
    np.testing.assert_array_equal(part.channels, buf.channels[:, -1:])


def test_slice_mono_and_sonare(tmp_path: Path) -> None:
    buf = audio_io.load_audio("t", str(write(tmp_path / "a.wav", stereo(2.0), subtype="FLOAT")))
    assert audio_io.slice_range("t", buf, None) is buf
    part = audio_io.slice_range("t", buf, TimeRange(start_sec=0.5, end_sec=1.5))
    assert part.frames == SR and part.window == (0.5, 1.5) and part.key == buf.key
    np.testing.assert_array_equal(part.channels, buf.channels[:, SR // 2 : SR * 3 // 2])
    warnings: list[str] = []
    clipped = audio_io.slice_range("t", buf, TimeRange(start_sec=1, end_sec=2.5), warnings)
    assert clipped.window == (1.0, 2.0) and clipped.frames == SR
    assert len(warnings) == 1 and "clipped to the length 2.000 s" in warnings[0]
    with pytest.raises(ToolError, match=r"start_sec 2 is not inside the audio .*2\.000 s"):
        audio_io.slice_range("t", buf, TimeRange(start_sec=2, end_sec=3))
    mono = part.mono()
    assert mono.shape == (SR,) and mono.flags.c_contiguous
    np.testing.assert_allclose(mono, part.channels.mean(axis=0), atol=1e-6)
    audio = audio_io.to_sonare(part)
    assert isinstance(audio, libsonare.Audio) and audio.sample_rate == SR


def test_tags_are_read_from_every_decoder_route(tmp_path: Path) -> None:
    for name, kwargs in [("t.flac", {}), ("t.mp3", {"format": "MP3"})]:
        path = tmp_path / name
        with sf.SoundFile(path, "w", SR, 2, **kwargs) as handle:
            handle.title = "Song"
            handle.artist = "Me"
            handle.write(stereo(0.2).T)
    assert dict(audio_io.load_audio("t", str(tmp_path / "t.flac")).info.tags) == {
        "title": "Song",
        "artist": "Me",
    }
    mp3 = audio_io.load_audio("t", str(tmp_path / "t.mp3")).info
    assert mp3.route == "libsonare"
    assert dict(mp3.tags) == {"title": "Song", "artist": "Me"}


# --- write arguments ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"bit_depth": 16, "quality": 0.5}, "mutually exclusive"),
        ({"format": "mp3", "bit_depth": 16}, "bit_depth applies to wav, flac and aiff"),
        ({"format": "flac", "bit_depth": "float32"}, "flac stores 16 or 24 bit"),
        ({"format": "wav", "quality": 0.5}, "quality applies to ogg, opus and mp3"),
        ({"format": "opus", "sample_rate": 44100}, "opus output is always 48000"),
        ({"format": "mp3", "sample_rate": 96000}, "mp3 supports sample rates"),
        ({"quality": 1.0001}, "less than or equal to 1"),
        ({"quality": -0.0001}, "greater than or equal to 0"),
        ({"sample_rate": 7999}, "greater than or equal to 8000"),
        ({"sample_rate": 384001}, "less than or equal to 384000"),
        ({"bit_depth": 20}, "bit_depth"),
        ({"bit_depth": 16.0}, "bit_depth"),
        ({"overwrite": 1}, "overwrite"),
        ({"format": "wma"}, "format"),
        ({"outptu": "x.wav"}, "Extra inputs"),
    ],
)
def test_write_args_rejections(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        args(**kwargs)


def test_write_args_accept_edges_and_describe_every_field() -> None:
    args(quality=0, format="ogg")
    args(quality=1, format="mp3")
    args(bit_depth="float32", format="aiff", sample_rate=384000)
    args(format="opus", sample_rate=48000)
    for model in (AudioWriteArgs, MultiAudioWriteArgs):
        props = model.model_json_schema()["properties"]
        assert all(p.get("description") for p in props.values()), model
    with pytest.raises(ValidationError, match="prefix"):
        MultiAudioWriteArgs.model_validate({"prefix": "a/b"})


# --- writing --------------------------------------------------------------------------------


LONG_OGG = """
import sys
import numpy as np
import soundfile as sf
from pathlib import Path
from libsonare_mcp.core import audio_write
sr = 48000
rng = np.random.default_rng(0)
data = (0.3 * rng.standard_normal((2, sr * 100))).astype(np.float32)
plan = audio_write.WritePlan("ogg", sr, 2, None, 0.3, {})
audio_write.encode("audio_edit", Path(sys.argv[1]), data, plan)
print(sf.info(sys.argv[1]).frames)
"""


def test_long_ogg_is_written_without_crashing_the_process(tmp_path: Path) -> None:
    """One write of 100 s of stereo kills libsndfile 1.2.2's Vorbis encoder outright."""
    target = tmp_path / "long.ogg"
    run = subprocess.run(
        [sys.executable, "-c", LONG_OGG, str(target)], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert int(run.stdout.split()[-1]) == 48000 * 100


def _source(tmp_path: Path, name: str = "in.wav", **kwargs: Any) -> audio_io.AudioBuffer:
    kwargs = kwargs or {"subtype": "PCM_24"}
    return audio_io.load_audio("t", str(write(tmp_path / name, stereo(), **kwargs)))


@pytest.mark.parametrize(
    ("fmt", "extra", "subtype", "sr", "tol"),
    [
        ("wav", {"bit_depth": 16}, "PCM_16", SR, 1e-3),
        ("wav", {"bit_depth": 24}, "PCM_24", SR, 1e-5),
        ("wav", {"bit_depth": "float32"}, "FLOAT", SR, 1e-7),
        ("flac", {"bit_depth": 16}, "PCM_16", SR, 1e-3),
        ("flac", {"bit_depth": 24}, "PCM_24", SR, 1e-5),
        ("aiff", {"bit_depth": 24}, "PCM_24", SR, 1e-5),
        ("ogg", {"quality": 0.3}, "VORBIS", SR, None),
        ("opus", {}, "OPUS", 48000, None),
        ("mp3", {"quality": 0.8}, "MPEG_LAYER_III", SR, None),
        ("mp3", {"quality": 1.0}, "MPEG_LAYER_III", SR, None),
    ],
)
def test_round_trip_per_format(
    tmp_path: Path,
    output_dir: Path,
    fmt: str,
    extra: dict[str, Any],
    subtype: str,
    sr: int,
    tol: float | None,
) -> None:
    src = _source(tmp_path)
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(format=fmt, **extra),
        src.channels,
        src.sample_rate,
        source=src.info,
        stem="in",
        tag=audio_write.output_tag("audio_edit"),
    )
    path = Path(entry["path"])
    assert path.parent == output_dir and path.name == f"in.edit.{fmt}"
    assert entry == {
        "path": str(path),
        "kind": "audio",
        "format": fmt,
        "duration": entry["duration"],
        "sample_rate": sr,
        "channels": 2,
    }
    assert entry["duration"] == pytest.approx(1.0, abs=1e-3)
    assert sf.info(str(path)).subtype == subtype
    back = audio_io.load_audio("t", str(path))
    assert back.n_channels == 2 and back.sample_rate == sr
    assert back.duration == pytest.approx(1.0, abs=0.1)
    if tol is not None:
        assert np.max(np.abs(back.channels - src.channels)) < tol
    else:
        mid = slice(SR // 4, SR // 2)
        assert rms(back.channels[1, mid]) == pytest.approx(0.25 / np.sqrt(2), rel=0.15)
    # Nothing but the output is left in the directory (no temp files, no reservations).
    assert [p.name for p in output_dir.iterdir()] == [path.name]


def test_defaults_follow_the_input(tmp_path: Path) -> None:
    for name, kwargs, fmt, subtype in [
        ("a.wav", {"subtype": "FLOAT"}, "wav", "FLOAT"),
        ("b.flac", {"subtype": "PCM_16"}, "flac", "PCM_16"),
        ("c.mp3", {"format": "MP3"}, "mp3", "MPEG_LAYER_III"),
        ("d.aiff", {"subtype": "PCM_24"}, "aiff", "PCM_24"),
    ]:
        src = _source(tmp_path, name, **kwargs)
        entry = audio_write.write_audio_output(
            "audio_edit",
            args(),
            src.channels,
            SR,
            source=src.info,
            stem=Path(name).stem,
            tag="edit",
        )
        assert entry["format"] == fmt and entry["sample_rate"] == SR
        assert sf.info(entry["path"]).subtype == subtype


def test_a_container_the_host_lacks_falls_back_or_refuses_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = sf.available_subtypes

    def without_opus(format: str | None = None) -> dict[str, str]:
        return {k: v for k, v in real(format).items() if k != "OPUS"}

    monkeypatch.setattr(audio_write.sf, "available_subtypes", without_opus)
    assert "opus" not in audio_write.writable_formats()
    warnings: list[str] = []
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(),
        stereo(0.2),
        SR,
        source=AudioInfo(path=None, format="opus"),
        stem="x",
        tag="edit",
        warnings=warnings,
    )
    assert entry["format"] == "wav" and warnings and "opus" in warnings[0]
    with pytest.raises(ToolError, match=r"audio_edit: this host cannot write opus\. Choose"):
        audio_write.write_audio_output(
            "audio_edit", args(format="opus"), stereo(0.2), SR, source=None, stem="x", tag="e"
        )


def test_unwritable_input_format_falls_back_to_wav24(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: None)
    info = AudioInfo(path=None, format="m4a")
    warnings: list[str] = []
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(),
        stereo(0.2),
        SR,
        source=info,
        stem="x",
        tag="edit",
        warnings=warnings,
    )
    assert entry["format"] == "wav" and sf.info(entry["path"]).subtype == "PCM_24"
    assert warnings and "m4a" in warnings[0]
    with pytest.raises(ToolError, match="m4a output needs ffmpeg"):
        audio_write.write_audio_output(
            "audio_edit", args(format="m4a"), stereo(0.2), SR, source=None, stem="x", tag="e"
        )
    generated = audio_write.write_audio_output(
        "audio_generate", args(), stereo(0.2), SR, source=None, stem="tone", tag="generate"
    )
    assert generated["format"] == "wav" and sf.info(generated["path"]).subtype == "PCM_24"


def test_flac_from_float_input_uses_24_bit(tmp_path: Path) -> None:
    src = _source(tmp_path, "f.wav", subtype="FLOAT")
    entry = audio_write.write_audio_output(
        "audio_edit", args(format="flac"), src.channels, SR, source=src.info, stem="f", tag="e"
    )
    assert sf.info(entry["path"]).subtype == "PCM_24"


def test_bit_depth_against_lossy_input_default(tmp_path: Path) -> None:
    src = _source(tmp_path, "c.mp3", format="MP3")
    with pytest.raises(ToolError, match="bit_depth applies to wav, flac and aiff, not mp3"):
        audio_write.write_audio_output(
            "audio_edit",
            args(bit_depth=16),
            src.channels,
            SR,
            source=src.info,
            stem="c",
            tag="e",
        )


def test_resampling_and_opus_rate(tmp_path: Path) -> None:
    src = _source(tmp_path)
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(sample_rate=22050),
        src.channels,
        SR,
        source=src.info,
        stem="in",
        tag="e",
    )
    info = sf.info(entry["path"])
    assert info.samplerate == 22050 and info.frames == pytest.approx(22050, abs=2)
    low = audio_write.write_audio_output(
        "audio_edit",
        args(format="opus"),
        stereo(1.0, 44100),
        44100,
        source=None,
        stem="in",
        tag="o",
    )
    assert low["sample_rate"] == 48000 and sf.info(low["path"]).samplerate == 48000
    odd = audio_write.write_audio_output(
        "audio_edit",
        args(format="mp3"),
        stereo(0.5, 96000),
        96000,
        source=None,
        stem="in",
        tag="m",
    )
    assert odd["sample_rate"] == 48000


def test_tags_carry_over(tmp_path: Path) -> None:
    path = tmp_path / "tagged.flac"
    with sf.SoundFile(path, "w", SR, 2, subtype="PCM_24") as handle:
        handle.title = "Song"
        handle.artist = "Me"
        handle.write(stereo(0.3).T)
    src = audio_io.load_audio("t", str(path))
    for fmt in ("wav", "flac", "ogg", "aiff"):
        entry = audio_write.write_audio_output(
            "audio_edit",
            args(format=fmt),
            src.channels,
            SR,
            source=src.info,
            stem="tagged",
            tag="edit",
        )
        with sf.SoundFile(entry["path"]) as handle:
            meta = handle.copy_metadata()
        assert meta.get("title") == "Song" and meta.get("artist") == "Me", fmt
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(format="mp3"),
        src.channels,
        SR,
        source=src.info,
        stem="tagged",
        tag="edit",
    )
    with sf.SoundFile(entry["path"]) as handle:
        assert handle.copy_metadata().get("title", "") == ""


def test_tpdf_dither() -> None:
    silence = np.zeros((1, 100_000), np.float32)
    q = audio_write.tpdf_quantize(silence, 16)
    assert q.dtype == np.int16 and set(np.unique(q)) <= {-1, 0, 1}
    # Rounded ±1 LSB triangular noise on silence: P(±1) = 1/8 each, variance 1/4.
    assert abs(float(q.mean())) < 0.01 and float(q.var()) == pytest.approx(0.25, abs=0.01)
    level = audio_write.tpdf_quantize(np.full((1, 100_000), 0.25, np.float32), 16)
    assert float(level.mean()) == pytest.approx(8192, abs=0.01)
    q24 = audio_write.tpdf_quantize(np.array([[0.5, -1.0, 1.0]], np.float32), 24)
    assert q24.dtype == np.int32
    assert (q24 >> 8)[0, 1] == -(2**23) and (q24 >> 8)[0, 2] == 2**23 - 1
    np.testing.assert_array_equal(audio_write.tpdf_quantize(silence, 16), q)


def test_explicit_output_rules(tmp_path: Path, output_dir: Path) -> None:
    src = _source(tmp_path)
    target = tmp_path / "sub" / "out.flac"
    entry = audio_write.write_audio_output(
        "audio_edit",
        args(output=str(target)),
        src.channels,
        SR,
        source=src.info,
        stem="in",
        tag="edit",
    )
    assert entry["path"] == str(target) and entry["format"] == "flac"
    with pytest.raises(ToolError, match=r"already exists.*overwrite: true.*in\.edit\.flac"):
        audio_write.write_audio_output(
            "audio_edit",
            args(output=str(target)),
            src.channels,
            SR,
            source=src.info,
            stem="in",
            tag="edit",
        )
    audio_write.write_audio_output(
        "audio_edit",
        args(output=str(target), overwrite=True, bit_depth=16),
        src.channels,
        SR,
        source=src.info,
        stem="in",
        tag="edit",
    )
    assert sf.info(str(target)).subtype == "PCM_16"
    with pytest.raises(ToolError, match=r"has a \.flac extension but format is 'wav'"):
        audio_write.write_audio_output(
            "audio_edit",
            args(output=str(tmp_path / "x.flac"), format="wav"),
            src.channels,
            SR,
            source=src.info,
            stem="in",
            tag="edit",
        )
    with pytest.raises(ToolError, match="cannot tell the format"):
        audio_write.write_audio_output(
            "audio_edit",
            args(output=str(tmp_path / "x.xyz")),
            src.channels,
            SR,
            source=src.info,
            stem="in",
            tag="edit",
        )
    # Writing over the input itself is allowed with overwrite.
    inplace = audio_write.write_audio_output(
        "audio_edit",
        args(output=str(src.info.path), overwrite=True),
        src.channels * 0.5,
        SR,
        source=src.info,
        stem="in",
        tag="edit",
    )
    assert inplace["path"] == str(src.info.path)


def test_dry_run_writes_and_reserves_nothing(tmp_path: Path, output_dir: Path) -> None:
    src = _source(tmp_path)
    warnings: list[str] = []
    plan = audio_write.write_audio_output(
        "audio_edit",
        args(format="mp3", dry_run=True),
        src.channels,
        SR,
        source=src.info,
        stem="in",
        tag=audio_write.output_tag("audio_edit", "trim", "Fade In"),
        warnings=warnings,
    )
    assert plan["path"].endswith("in.edit.trim-fade-in.mp3")
    assert plan["exists"] is False and plan["plan"]["quality"] == 0.3
    assert not any(output_dir.iterdir()) if output_dir.exists() else True


def test_empty_output_is_detected(
    tmp_path: Path, output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _source(tmp_path)

    class Empty:
        frames = 0

    monkeypatch.setattr(audio_io.sf, "info", lambda path: Empty())
    with pytest.raises(ToolError, match=r"empty or truncated file .*Write to flac or wav instead"):
        audio_write.write_audio_output(
            "audio_edit",
            args(format="ogg"),
            src.channels,
            SR,
            source=src.info,
            stem="in",
            tag="edit",
        )
    assert list(output_dir.iterdir()) == []


def test_multi_file_outputs(tmp_path: Path, output_dir: Path) -> None:
    src = _source(tmp_path)
    parts = [("harmonic", src.channels), ("percussive", src.channels[:1])]
    multi = MultiAudioWriteArgs.model_validate({"format": "flac"})
    entries = audio_write.write_audio_outputs(
        "audio_separate", multi, parts, SR, source=src.info, stem="in"
    )
    names = [Path(e["path"]).name for e in entries]
    assert names == ["in.separate.harmonic.flac", "in.separate.percussive.flac"]
    assert [e["channels"] for e in entries] == [2, 1]
    with pytest.raises(ToolError, match="already exist"):
        audio_write.write_audio_outputs(
            "audio_separate", multi, parts, SR, source=src.info, stem="in"
        )
    custom = MultiAudioWriteArgs.model_validate(
        {"output_dir": str(tmp_path / "parts"), "prefix": "song", "dry_run": True}
    )
    planned = audio_write.write_audio_outputs(
        "audio_split",
        custom,
        [("001", src.channels), ("002", src.channels)],
        SR,
        source=src.info,
        stem="in",
    )
    assert [Path(e["path"]).name for e in planned] == ["song.split.001.wav", "song.split.002.wav"]
    assert not (tmp_path / "parts").exists() or not any((tmp_path / "parts").iterdir())


def test_multi_file_failure_writes_nothing(
    tmp_path: Path, output_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _source(tmp_path)
    real = audio_write.encode
    calls: list[int] = []

    def flaky(tool: str, path: Path, channels: np.ndarray, plan: audio_write.WritePlan) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise ToolError("boom")
        real(tool, path, channels, plan)

    monkeypatch.setattr(audio_write, "encode", flaky)
    multi = MultiAudioWriteArgs.model_validate({})
    with pytest.raises(ToolError, match="boom"):
        audio_write.write_audio_outputs(
            "audio_split",
            multi,
            [("001", src.channels), ("002", src.channels)],
            SR,
            source=src.info,
            stem="in",
        )
    assert list(output_dir.iterdir()) == []
