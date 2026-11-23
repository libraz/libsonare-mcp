"""PPQ and seconds on a tempo map: the one place that converts between them.

Uses ``Project.ppq_to_seconds`` / ``Project.seconds_to_ppq`` where this libsonare has them;
otherwise composes the public ``RealtimeEngine.sample_at_ppq`` (exact to one sample at the
project's rate; tempo records, which carry no rate, use 192 kHz) and inverts it by
bisection. A position before the first segment runs at the first tempo; a negative position
is refused. A converter reads the tempo map as it was when built. Imports only ``libsonare``
and ``errors``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import libsonare

from .errors import ToolError

TempoSource = libsonare.Project | Sequence[Mapping[str, float]]

RECORDS_SAMPLE_RATE = 192000
MAX_PPQ = 1e12
_BISECTIONS = 80


def core_tempo(rows: Sequence[Mapping[str, float]]) -> list[dict[str, float]]:
    """Tempo rows in this side's keys as the core's ``set_tempo_segments`` takes them."""
    return [
        {"start_ppq": r["start_ppq"], "bpm": r["tempo_bpm"], "end_bpm": r.get("end_tempo_bpm", 0.0)}
        for r in rows
    ]


def _engine(source: TempoSource) -> tuple[libsonare.RealtimeEngine, int]:
    """A realtime engine on the tempo map of a Project or of tempo records, with its rate."""
    if isinstance(source, libsonare.Project):
        rate, segments = round(source.sample_rate), source.tempo_segments()
    else:
        rate, segments = RECORDS_SAMPLE_RATE, core_tempo(source)
    engine = libsonare.RealtimeEngine(rate)
    if segments:
        engine.set_tempo_segments(segments)
    return engine, rate


def ppq_to_seconds_fn(source: TempoSource) -> Callable[[float], float]:
    """PPQ to seconds on a tempo map: a Project, or ``{start_ppq, tempo_bpm[, end_tempo_bpm]}``
    records."""
    native = getattr(source, "ppq_to_seconds", None)
    if native is not None:
        return lambda ppq: float(native(ppq))
    engine, rate = _engine(source)

    def convert(ppq: float) -> float:
        if ppq < 0:
            raise ToolError(f"tempo map: position {ppq:g} PPQ is before the start. Pass 0 or more.")
        return engine.sample_at_ppq(ppq) / rate

    return convert


def seconds_to_ppq_fn(source: TempoSource) -> Callable[[float], float]:
    """Seconds to PPQ on a tempo map: the inverse of :func:`ppq_to_seconds_fn`."""
    native = getattr(source, "seconds_to_ppq", None)
    if native is not None:
        return lambda sec: float(native(sec))
    engine, rate = _engine(source)

    def convert(sec: float) -> float:
        if sec < 0:
            raise ToolError(f"tempo map: position {sec:g} s is before the start. Pass 0 or more.")
        target = sec * rate
        if target == 0.0:
            return 0.0
        low, high = 0.0, 1.0
        while engine.sample_at_ppq(high) < target:
            if high >= MAX_PPQ:
                raise ToolError(
                    f"tempo map: {sec:g} s is beyond the representable range. Pass a shorter time."
                )
            low, high = high, min(high * 2.0, MAX_PPQ)
        for _ in range(_BISECTIONS):
            mid = (low + high) / 2.0
            if mid in (low, high):
                break
            if engine.sample_at_ppq(mid) >= target:
                high = mid
            else:
                low = mid
        return high

    return convert
