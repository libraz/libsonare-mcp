"""midi_edit transpose to a target key takes the target's mode into account."""

from __future__ import annotations

from typing import Any

import pytest

from libsonare_mcp.core import piece as core_piece
from libsonare_mcp.core.schema import ToolContext
from libsonare_mcp.tools import midi_edit

C_MAJOR = [60, 64, 67, 60, 64, 67]


def _transposed(pitches: list[int], to_key: str) -> list[int]:
    notes: list[dict[str, Any]] = [
        {"pitch": p, "start_ppq": i, "length_ppq": 1, "velocity": 90} for i, p in enumerate(pitches)
    ]
    model = midi_edit.MidiEditInput.model_validate(
        {
            "source": [{"name": "lead", "notes": notes}],
            "ops": [{"op": "transpose", "to_key": to_key}],
        }
    )
    piece = core_piece.load_piece("midi_edit", model.source)
    midi_edit._apply_all(piece, piece.pick("midi_edit", None), list(model.ops), ToolContext("t"))
    return [n["pitch"] for n in piece.parts[0].notes]


@pytest.mark.parametrize(
    ("to_key", "shift"),
    [("D major", 2), ("A minor", 0), ("D minor", 5), ("C minor", 3), ("E minor", -5)],
)
def test_transpose_to_key_moves_the_detected_key_to_the_named_mode(to_key, shift) -> None:
    assert _transposed(C_MAJOR, to_key) == [p + shift for p in C_MAJOR]
