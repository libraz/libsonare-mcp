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
from typing import Any, Literal, Protocol

import anyio.from_thread
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base of every tool input model: unknown keys are errors and nothing is coerced."""

    model_config = ConfigDict(extra="forbid", strict=True)


Detail = Literal["concise", "full"]
DETAIL_FIELD = Field(
    default="concise",
    description="'concise' returns the summary and the most useful fields; 'full' returns all.",
)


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
    """A handler's output: JSON-able data and at most one PNG image."""

    data: dict[str, Any]
    image: bytes | None = None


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
