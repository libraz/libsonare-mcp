"""The tool definition contract every ``tools/*.py`` module fills in.

A tool is a pydantic input model (unknown keys rejected, no type coercion), an async
handler that returns a :class:`ToolResult`, and the metadata the server needs to list it
and to keep its output inside the response budget. Annotations are not declared per tool;
the server derives them from ``read_only``.
"""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import anyio.from_thread
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    ValidationInfo,
    model_validator,
)
from pydantic_core import core_schema


class StrictModel(BaseModel):
    """Base of every tool input model: unknown keys are errors and nothing is coerced.

    Non-finite numbers are refused, so ``NaN`` / ``Infinity`` never reach a handler.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class OneOf:
    """``Annotated[int, OneOf(16, 24)]``: an integer restricted to the listed values.

    Use this instead of ``Literal[16, 24]``: pydantic accepts ``16.0`` for an integer
    ``Literal`` even in strict mode, while a strict ``int`` refuses it.
    """

    def __init__(self, *values: int) -> None:
        self.values = tuple(sorted(set(values)))

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> Any:
        def check(value: int) -> int:
            if value not in self.values:
                raise ValueError(f"must be one of {list(self.values)}")
            return value

        return core_schema.no_info_after_validator_function(check, handler(source))

    def __get_pydantic_json_schema__(self, schema: Any, handler: GetJsonSchemaHandler) -> Any:
        result = handler(schema)
        result["enum"] = list(self.values)
        return result


class TimeSignature(StrictModel):
    """A time signature."""

    numerator: int = Field(ge=1, le=32, description="Beats per bar, 1-32.")
    denominator: Annotated[int, OneOf(1, 2, 4, 8, 16, 32)] = Field(
        description="Beat unit: 1, 2, 4, 8, 16 or 32."
    )


Detail = Literal["concise", "full"]
DETAIL_FIELD: Any = Field(
    default="concise",
    description="'concise' returns the summary and the most useful fields; 'full' returns all.",
)


class DetailArgs(StrictModel):
    """Base of every tool input model: the ``detail`` level every tool accepts."""

    detail: Detail = DETAIL_FIELD


MAX_NOTES = 100000
# Bounds of every paged list's ``offset`` and ``limit`` arguments.
MAX_OFFSET = 2**31 - 1
MAX_LIMIT = 1000
MAX_TRACKS = 64
# Steps one call may carry (edit ops, processor chains) and the largest seed a tool accepts.
MAX_OPS = 64
MAX_SEED = 0xFFFFFFFF
DEFAULT_VELOCITY = 96
DRUM_CHANNEL = 9


class InlineNote(StrictModel):
    """One note of an inline track."""

    pitch: int = Field(ge=0, le=127, description="MIDI pitch 0-127 (60 = middle C).")
    start_ppq: float = Field(ge=0, description="Start in quarter notes.")
    length_ppq: float = Field(gt=0, description="Length in quarter notes.")
    velocity: int = Field(
        default=DEFAULT_VELOCITY,
        ge=1,
        le=127,
        description="Velocity 1-127 (default 96); 0 is refused because MIDI 1.0 reads it as a "
        "note-off.",
    )


class InlineTrack(StrictModel):
    """An inline track: notes with the instrument they play."""

    name: str | None = Field(default=None, description="Track name (default 'track N').")
    program: int = Field(default=0, ge=0, le=127, description="General MIDI program 0-127.")
    channel: int | None = Field(
        default=None,
        ge=0,
        le=15,
        description="MIDI channel 0-15; 9 for drums. Default: 9 for drum tracks, else the "
        "lowest free channel.",
    )
    is_drum: bool = Field(default=False, description="A drum track (channel 9).")
    notes: list[InlineNote] = Field(max_length=MAX_NOTES, description="The track's notes.")

    @model_validator(mode="after")
    def _channel(self) -> InlineTrack:
        if self.is_drum and self.channel not in (None, DRUM_CHANNEL):
            raise ValueError(f"a drum track plays on channel 9, not {self.channel}")
        if not self.is_drum and self.channel == DRUM_CHANNEL:
            raise ValueError("channel 9 is the drum channel; set is_drum: true on the track")
        return self


InlineSource = str | Annotated[list[InlineTrack], Field(min_length=1, max_length=MAX_TRACKS)]
"""Inline tracks, or the path of a .mid or project file."""


class PpqRange(StrictModel):
    """A half-open window in quarter notes."""

    start_ppq: float = Field(ge=0, description="Window start in quarter notes.")
    end_ppq: float = Field(gt=0, description="Window end in quarter notes; after start_ppq.")

    @model_validator(mode="after")
    def _ordered(self) -> PpqRange:
        if self.end_ppq <= self.start_ppq:
            raise ValueError(
                f"end_ppq ({self.end_ppq}) must be greater than start_ppq ({self.start_ppq})"
            )
        return self


class Fixtures(Protocol):
    """Paths of the generated test inputs; the implementation lives in ``tests/conftest.py``."""

    @property
    def directory(self) -> Path: ...
    @property
    def sine_440(self) -> Path: ...
    @property
    def clicks_120(self) -> Path: ...
    @property
    def damaged(self) -> Path: ...
    @property
    def lowpassed(self) -> Path: ...
    @property
    def progression_c(self) -> Path: ...
    @property
    def song_3min(self) -> Path: ...
    @property
    def smf_two_tracks(self) -> Path: ...
    @property
    def song_am(self) -> Path: ...
    @property
    def song_am_offset(self) -> Path: ...
    @property
    def project_song(self) -> Path: ...


ProgressFn = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass
class ToolContext:
    """Per-call state handed to a handler.

    ``stem`` names derived files (the response spill); a handler sets it to its input's stem.
    Decode and analysis caches are process-wide singletons in ``core.cache``.
    """

    tool: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    stem: str | None = None
    _progress: ProgressFn | None = None

    async def progress(self, fraction: float, message: str | None = None) -> None:
        """Report progress in ``[0, 1]``; a no-op when the caller asked for none."""
        if self._progress is not None:
            await self._progress(min(max(fraction, 0.0), 1.0), 1.0, message)

    def progress_from_thread(self, fraction: float, message: str | None = None) -> None:
        """Report progress from a worker thread started by ``anyio.to_thread``."""
        if self._progress is not None:
            anyio.from_thread.run(self.progress, fraction, message)

    def cancelled(self) -> bool:
        """Whether the call has been cancelled; usable as a libsonare ``cancel`` callback."""
        return self.cancel_event.is_set()


@dataclass
class ToolResult:
    """A handler's output: JSON-able data and at most one PNG image.

    ``paged`` names the truncatable fields the call's ``offset`` was applied to, so the
    response budget continues their paging from it and every other list from 0.
    """

    data: dict[str, Any]
    image: bytes | None = None
    paged: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolDef:
    """Everything the server needs to list, validate, run and budget one tool."""

    name: str
    title: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any, ToolContext], Awaitable[ToolResult]]
    read_only: bool
    truncatable: tuple[str, ...]
    budget_probe: Callable[[Fixtures], dict[str, Any]]


def no_repeats(value: list[Any] | None, info: ValidationInfo) -> list[Any] | None:
    """Field validator for a list of choices: each may be named once."""
    if value is not None and len(set(value)) != len(value):
        raise ValueError(f"{info.field_name} must not repeat")
    return value


def op_field(name: str) -> Any:
    """The ``op`` discriminator field of one operation model in an ``ops`` list."""
    return Field(description=f"Operation name: '{name}'.")
