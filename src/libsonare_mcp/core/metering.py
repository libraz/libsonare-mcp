"""Measurement conventions the tools report against.

The BS.1770 meter windows and the edges of the low / mid / high band balance. Every tool
that reports a momentary or short-term level, or a band balance, uses these values.
"""

from __future__ import annotations

MOMENTARY_WINDOW_SEC = 0.4
SHORT_TERM_WINDOW_SEC = 3.0
METER_HOP_SEC = 0.1
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
