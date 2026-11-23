"""The audio_acoustics summary sentence words an unmeasured value as not measured."""

from __future__ import annotations

from typing import Any

import pytest

from libsonare_mcp.core.response import ABSENT
from libsonare_mcp.tools.room import _acoustics_summary

IR = {
    "rt60_sec": 0.8,
    "edt_sec": 0.7,
    "c50_db": 3.0,
    "c80_db": 5.0,
    "confidence": 0.9,
}
ESTIMATE: dict[str, Any] = {
    "volume_m3": 100.0,
    "dimensions": {"length_m": 7.0, "width_m": 5.0, "height_m": 3.0},
    "drr_db": 2.0,
    "confidence": 0.5,
}


@pytest.mark.parametrize("field", ["confidence", "edt_sec", "c50_db"])
def test_ir_summary_leaves_no_sentinel_text(field: str) -> None:
    text = _acoustics_summary("ir", {**IR, field: ABSENT})
    assert "ABSENT" not in text and "not measured" in text


@pytest.mark.parametrize("field", ["drr_db", "confidence"])
def test_estimate_summary_leaves_no_sentinel_text(field: str) -> None:
    text = _acoustics_summary("estimate", {**ESTIMATE, field: ABSENT})
    assert "ABSENT" not in text and "not measured" in text


def test_estimate_summary_leaves_no_sentinel_text_for_a_missing_dimension() -> None:
    dims = {**ESTIMATE["dimensions"], "height_m": ABSENT}
    text = _acoustics_summary("estimate", {**ESTIMATE, "dimensions": dims})
    assert "ABSENT" not in text and "not measured" in text
