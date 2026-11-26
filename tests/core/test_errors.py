from __future__ import annotations

import json
from typing import Any

import libcantus
import libsonare
import numpy as np
import pytest

from libsonare_mcp.core import errors
from libsonare_mcp.core.errors import ToolError, is_library_error, library_message, not_supported

SonareCode = libsonare.ErrorCode
CantusCode = libcantus.ErrorCode
ARGS = {"tempo_bpm": 120, "n": 2}


def test_every_libsonare_code_has_a_hint() -> None:
    assert set(errors._SONARE_HINTS) == set(SonareCode)


def test_every_libcantus_code_has_a_hint() -> None:
    assert set(errors._CANTUS_HINTS) == set(CantusCode)


@pytest.mark.parametrize("code", list(SonareCode))
def test_libsonare_code_maps_by_code_not_message(code: Any) -> None:
    exc = libsonare.SonareError(int(code), "zzz garbage that matches nothing")
    text = library_message("audio_info", exc, ARGS)
    assert text.startswith("audio_info: ")
    assert "zzz garbage that matches nothing" in text
    what, _ = errors._SONARE_HINTS[code]
    assert what in text


@pytest.mark.parametrize(
    "code",
    [SonareCode.OK, SonareCode.INVALID_STATE, SonareCode.STALE_RESULT, SonareCode.UNKNOWN],
)
def test_internal_codes_say_retry_will_not_help(code: Any) -> None:
    text = library_message("t", libsonare.SonareError(int(code), "x"), None)
    assert "Retrying this call will not help; report the arguments and this message." in text


def test_unknown_numeric_code_reads_as_unknown() -> None:
    text = library_message("t", libsonare.SonareError(1234, "x"), None)
    assert "Retrying this call will not help" in text


def test_invalid_format_text_follows_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    exc = libsonare.SonareError(int(SonareCode.INVALID_FORMAT), "bad")
    monkeypatch.setattr(errors.shutil, "which", lambda name: None)
    assert "Install ffmpeg" in library_message("t", exc, None)
    monkeypatch.setattr(errors.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    text = library_message("t", exc, None)
    assert "Install ffmpeg" not in text and "ffmpeg is available" in text


def test_value_error_is_an_argument_error() -> None:
    exc = libsonare.SonareValueError(
        "resample: target_sample_rate must be an integer in [8000, 384000]"
    )
    text = library_message("audio_edit", exc, ARGS)
    assert text == (
        "audio_edit: libsonare refused a value: resample: target_sample_rate must be an integer in "
        "[8000, 384000]. Change the argument it names; if it names none of this tool's "
        'arguments, it was computed from: {"tempo_bpm":120,"n":2}.'
    )


def test_invalid_parameter_code_reads_like_a_value_error() -> None:
    exc = libsonare.SonareError(int(SonareCode.INVALID_PARAMETER), "x")
    text = library_message("t", exc, ARGS)
    assert (
        "libsonare refused a value: [4] x." in text
        and json.dumps(ARGS, separators=(",", ":")) in text
    )


def test_native_invalid_parameter_uses_the_value_error_subclass() -> None:
    with pytest.raises(libsonare.SonareValueError, match=r"resample: target_sample_rate") as caught:
        libsonare.resample([0.0], 48000, 0)
    assert isinstance(caught.value, libsonare.SonareError)
    assert isinstance(caught.value, ValueError)
    assert caught.value.code is SonareCode.INVALID_PARAMETER


def test_fix_replaces_the_code_advice() -> None:
    exc = libsonare.SonareError(int(SonareCode.INVALID_STATE), "x")
    text = library_message("t: op", exc, ARGS, fix="Change this op.")
    assert text == "t: op: libsonare refused the call in its current state: [7] x. Change this op."


def test_fix_on_a_refused_value_keeps_the_arguments() -> None:
    exc = libsonare.SonareValueError("x")
    assert library_message("t", exc, ARGS, fix="Change n.") == (
        't: libsonare refused a value: x. Change n. Arguments: {"tempo_bpm":120,"n":2}.'
    )
    assert (
        library_message("t", exc, fix="Change n.") == "t: libsonare refused a value: x. Change n."
    )


def test_conversions_are_listed_when_given() -> None:
    exc = libsonare.SonareValueError("bpm must be positive")
    conv = {"tempo_bpm": "bpm", "gain_db": "gain"}
    text = library_message("t", exc, ARGS, conv)
    assert text.endswith("\nConverted arguments: tempo_bpm→bpm, gain_db→gain")
    assert "Converted arguments" not in library_message("t", exc, ARGS)
    assert "Converted arguments" not in library_message("t", exc, ARGS, {})


def test_long_arguments_are_truncated() -> None:
    text = library_message("t", libsonare.SonareValueError("x"), {"a": "y" * 2000})
    assert len(text) < 700 and "..." in text


def _raise_type_error_in(module_name: str) -> TypeError:
    """A TypeError whose innermost frame belongs to a module of the given name."""
    scope: dict[str, Any] = {"__name__": module_name}
    exec(compile("def fail():\n    raise TypeError('x')\n", "<fake>", "exec"), scope)
    with pytest.raises(TypeError) as info:
        scope["fail"]()
    return info.value


def test_type_error_from_a_libsonare_frame_is_a_library_error() -> None:
    exc = _raise_type_error_in("libsonare._runtime")
    assert is_library_error(exc)
    assert "libsonare refused a value" in library_message("t", exc, ARGS)


def test_type_error_from_elsewhere_is_not_a_library_error() -> None:
    with pytest.raises(TypeError) as info:
        len(5)  # type: ignore[arg-type]
    assert not is_library_error(info.value)
    assert not is_library_error(TypeError("never raised"))
    with pytest.raises(TypeError) as numpy_info:
        np.zeros("x")  # type: ignore[call-overload]
    assert not is_library_error(numpy_info.value)
    assert not is_library_error(_raise_type_error_in("libsonare_mcp.tools.x"))
    assert "internal error (TypeError" in library_message("t", info.value, None)


def test_plain_value_error_is_not_a_library_error() -> None:
    assert not is_library_error(ValueError("resample: target_sample_rate is out of range"))
    assert not is_library_error(RuntimeError("[4] looks like a libsonare message"))


def test_library_errors_are_recognized_by_type() -> None:
    assert is_library_error(libsonare.SonareError(int(SonareCode.UNKNOWN), "x"))
    assert is_library_error(libsonare.SonareValueError("x"))
    assert is_library_error(libcantus.CantusError("x", CantusCode.INTERNAL))


@pytest.mark.parametrize("code", list(CantusCode))
def test_libcantus_code_maps_by_code_not_message(code: Any) -> None:
    exc = libcantus.CantusError("zzz garbage", code)
    text = library_message("theory_lookup", exc, ARGS)
    what, fix = errors._CANTUS_HINTS[code]
    assert text == f"theory_lookup: {what}: zzz garbage. {fix}"


def test_libcantus_no_solution_names_the_index() -> None:
    exc = libcantus.NoSolutionError("stuck", at=3)
    assert "at index 3: stuck" in library_message("t", exc, None)


def test_not_supported_names_the_missing_entry() -> None:
    err = not_supported("project_bounce", "rendering a project", "Project.bounce")
    assert isinstance(err, ToolError)
    assert str(err) == (
        "project_bounce: rendering a project needs libsonare Project.bounce, which this "
        "libsonare does not provide. Update libsonare."
    )
