"""Pitch-class and MIDI note names, spelled with sharps."""

from __future__ import annotations

PITCH_CLASS_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(midi: int) -> str:
    """``60`` -> ``"C4"``: the pitch class and the octave, middle C in octave 4."""
    return f"{PITCH_CLASS_NAMES[midi % 12]}{midi // 12 - 1}"
