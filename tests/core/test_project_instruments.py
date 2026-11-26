"""Instrument spec validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from libsonare_mcp.core.project_instruments import Sf2Instrument


@pytest.mark.parametrize("given", [{"bank_msb": 1}, {"bank_lsb": 1}])
def test_sf2_instrument_refuses_half_a_bank_pair(given: dict[str, int]) -> None:
    with pytest.raises(ValidationError, match="bank_msb and bank_lsb"):
        Sf2Instrument.model_validate({"kind": "sf2", "sound_font_path": "a.sf2", **given})


def test_sf2_instrument_accepts_both_bank_bytes_or_neither() -> None:
    Sf2Instrument(kind="sf2", sound_font_path="a.sf2", bank_msb=0, bank_lsb=1)
    Sf2Instrument(kind="sf2", sound_font_path="a.sf2")
