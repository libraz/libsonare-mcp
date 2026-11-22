"""Reading a libsonare room estimate whose unmeasured values come back as NaN.

``estimate_room`` reports a value it could not measure (no fittable decay, silence) as NaN
rather than refusing. Tools show such a value as ``null`` and name it in one warning.
"""

from __future__ import annotations

import math
from typing import Any

ROOM_FIELDS = ("volume", "length_m", "width_m", "height_m")


def unmeasured_room_fields(estimate: Any) -> list[str]:
    """The :data:`ROOM_FIELDS` of ``estimate`` that are NaN or infinite."""
    return [name for name in ROOM_FIELDS if not math.isfinite(float(getattr(estimate, name)))]


def room_warning(estimate: Any) -> str | None:
    """One warning naming the unmeasured room fields, or ``None`` when all were measured."""
    missing = unmeasured_room_fields(estimate)
    if not missing:
        return None
    return (
        f"The room estimate has no measured {', '.join(missing)} (no fittable reverb decay, "
        "or silence); those values are null."
    )
