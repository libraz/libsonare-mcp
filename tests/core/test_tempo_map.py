from __future__ import annotations

import math

import libsonare
import pytest

from libsonare_mcp.core import _tempo_map
from libsonare_mcp.core._tempo_map import RECORDS_SAMPLE_RATE, ppq_to_seconds_fn, seconds_to_ppq_fn
from libsonare_mcp.core.errors import ToolError

ONE_SAMPLE = 1.0 / RECORDS_SAMPLE_RATE
CONSTANT = [{"start_ppq": 0.0, "tempo_bpm": 120.0}]
TWO_SEGMENTS = [
    {"start_ppq": 0.0, "tempo_bpm": 120.0},
    {"start_ppq": 8.0, "tempo_bpm": 60.0},
]
RAMP = [
    {"start_ppq": 0.0, "tempo_bpm": 60.0, "end_tempo_bpm": 120.0},
    {"start_ppq": 8.0, "tempo_bpm": 120.0},
]


def ramp_seconds(ppq: float) -> float:
    """Closed form of a tempo that rises linearly in PPQ from 60 to 120 BPM over 8 PPQ."""
    if ppq <= 8.0:
        return 8.0 * math.log((60.0 + 7.5 * ppq) / 60.0)
    return 8.0 * math.log(2.0) + (ppq - 8.0) * 0.5


def test_constant_tempo_is_half_a_second_per_ppq() -> None:
    to_sec, to_ppq = ppq_to_seconds_fn(CONSTANT), seconds_to_ppq_fn(CONSTANT)
    for ppq in (0.0, 0.25, 1.0, 7.5, 64.0):
        assert to_sec(ppq) == pytest.approx(ppq * 0.5, abs=ONE_SAMPLE)
        assert to_ppq(ppq * 0.5) == pytest.approx(ppq, abs=4 * ONE_SAMPLE)


def test_two_segment_map() -> None:
    to_sec, to_ppq = ppq_to_seconds_fn(TWO_SEGMENTS), seconds_to_ppq_fn(TWO_SEGMENTS)
    assert to_sec(8.0) == pytest.approx(4.0, abs=ONE_SAMPLE)
    assert to_sec(10.0) == pytest.approx(6.0, abs=ONE_SAMPLE)
    assert to_ppq(6.0) == pytest.approx(10.0, abs=ONE_SAMPLE * 2)
    assert to_ppq(2.0) == pytest.approx(4.0, abs=ONE_SAMPLE * 4)


def test_linear_ramp_matches_the_closed_form() -> None:
    to_sec, to_ppq = ppq_to_seconds_fn(RAMP), seconds_to_ppq_fn(RAMP)
    for ppq in (0.5, 2.0, 4.0, 7.0, 8.0, 12.0):
        assert to_sec(ppq) == pytest.approx(ramp_seconds(ppq), abs=ONE_SAMPLE)
        sec = ramp_seconds(ppq)
        assert to_sec(to_ppq(sec)) == pytest.approx(sec, abs=ONE_SAMPLE)


@pytest.mark.parametrize("records", [CONSTANT, TWO_SEGMENTS, RAMP], ids=["constant", "two", "ramp"])
def test_round_trip_to_one_sample_across_tempo_changes(records) -> None:
    to_sec, to_ppq = ppq_to_seconds_fn(records), seconds_to_ppq_fn(records)
    for ppq in (0.0, 0.1, 3.3, 7.999, 8.0, 8.001, 15.5, 40.0):
        assert to_ppq(to_sec(ppq)) == pytest.approx(ppq, abs=ONE_SAMPLE * 4)
    for sec in (0.0, 0.7, 3.9, 4.0, 4.1, 9.99):
        assert to_sec(to_ppq(sec)) == pytest.approx(sec, abs=ONE_SAMPLE)


def test_project_and_records_agree() -> None:
    project = libsonare.Project()
    project.set_sample_rate(48000)
    project.set_tempo_segments(
        [{"start_ppq": 0.0, "bpm": 120.0, "end_bpm": 0.0}, {"start_ppq": 8.0, "bpm": 60.0}]
    )
    for ppq in (1.0, 8.0, 9.5):
        assert ppq_to_seconds_fn(project)(ppq) == pytest.approx(
            ppq_to_seconds_fn(TWO_SEGMENTS)(ppq), abs=1 / 48000
        )
    sec = ppq_to_seconds_fn(project)(9.5)
    assert seconds_to_ppq_fn(project)(sec) == pytest.approx(9.5, abs=4 / 48000)


def test_project_conversions_use_the_native_project_entries(monkeypatch) -> None:
    project = libsonare.Project()

    def no_record_fallback(_source):
        pytest.fail("a Project must use its native tempo conversion entries")

    monkeypatch.setattr(_tempo_map, "_engine", no_record_fallback)
    assert ppq_to_seconds_fn(project)(4.0) == pytest.approx(2.0)
    assert seconds_to_ppq_fn(project)(2.0) == pytest.approx(4.0)


def test_position_before_the_first_segment_runs_at_the_first_tempo() -> None:
    late = [{"start_ppq": 4.0, "tempo_bpm": 60.0}, {"start_ppq": 8.0, "tempo_bpm": 120.0}]
    assert ppq_to_seconds_fn(late)(2.0) == pytest.approx(2.0, abs=ONE_SAMPLE)
    assert seconds_to_ppq_fn(late)(2.0) == pytest.approx(2.0, abs=ONE_SAMPLE * 2)


def test_empty_map_uses_the_default_tempo() -> None:
    assert ppq_to_seconds_fn([])(4.0) == pytest.approx(2.0, abs=ONE_SAMPLE)


def test_a_negative_position_is_refused() -> None:
    with pytest.raises(ToolError, match=r"tempo map: position -1 PPQ is before the start"):
        ppq_to_seconds_fn(CONSTANT)(-1.0)
    with pytest.raises(ToolError, match=r"tempo map: position -0\.5 s is before the start"):
        seconds_to_ppq_fn(CONSTANT)(-0.5)


def test_a_time_beyond_the_range_is_refused() -> None:
    with pytest.raises(ToolError, match=r"beyond the representable range"):
        seconds_to_ppq_fn(CONSTANT)(1e12)


def test_time_zero_is_ppq_zero_on_a_record_tempo_map() -> None:
    assert seconds_to_ppq_fn([{"start_ppq": 0.0, "tempo_bpm": 120.0}])(0.0) == 0.0
