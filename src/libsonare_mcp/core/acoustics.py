"""Read optional geometry from a libsonare room estimate.

When the recording has no measurable decay, ``estimate_room`` returns ``None`` for the
geometry fields. Tools leave those values out and name them in one warning.
"""

from __future__ import annotations

import libsonare

ROOM_FIELDS = ("volume", "length_m", "width_m", "height_m")


def unmeasured_room_fields(estimate: libsonare.RoomEstimate) -> list[str]:
    """The geometry fields whose measurements are absent."""
    missing = []
    for name in ROOM_FIELDS:
        value = getattr(estimate, name)
        if value is None:
            missing.append(name)
    return missing


def room_warning(estimate: libsonare.RoomEstimate) -> str | None:
    """One warning naming the unmeasured room fields, or ``None`` when all were measured."""
    missing = unmeasured_room_fields(estimate)
    if not missing:
        return None
    return (
        f"The room estimate has no measured {', '.join(missing)} (no fittable reverb decay, "
        "or silence); those values are left out."
    )
