"""midi_edit says so when a meter-aware edit runs on a piece that changes meter."""

from __future__ import annotations

from libsonare_mcp.core import piece as core_piece
from libsonare_mcp.core.schema import ToolContext
from libsonare_mcp.tools import midi_edit

NOTES = [{"pitch": 60, "start_ppq": float(i), "length_ppq": 1.0, "velocity": 80} for i in range(12)]


def _warnings(second: tuple[int, int]) -> list[str]:
    model = midi_edit.MidiEditInput.model_validate(
        {"source": [{"name": "lead", "notes": NOTES}], "ops": [{"op": "humanize"}]}
    )
    piece = core_piece.load_piece("midi_edit", model.source)
    piece.meter = [
        {"start_ppq": 0.0, "numerator": 4, "denominator": 4},
        {"start_ppq": 8.0, "numerator": second[0], "denominator": second[1]},
    ]
    state = midi_edit._apply_all(
        piece, piece.pick("midi_edit", None), list(model.ops), ToolContext("midi_edit")
    )
    return state.warnings


def test_humanize_warns_that_it_used_the_first_meter_for_a_piece_that_changes_meter() -> None:
    warnings = _warnings((3, 4))
    assert any("changes meter" in w and "4/4" in w for w in warnings), warnings


def test_humanize_is_silent_when_the_meter_never_changes() -> None:
    assert not any("meter" in w for w in _warnings((4, 4)))
