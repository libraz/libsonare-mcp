"""Running blocking library work off the event loop, bounded and cancellable.

Every libsonare / libcantus call and every subprocess runs under one process-wide
``CapacityLimiter`` (``SONARE_MCP_MAX_CONCURRENCY``, default 2). ctypes releases the GIL
during a native call, so calls in worker threads really overlap. On cancellation the
worker thread is abandoned: the call's ``cancel_event`` is set (libsonare APIs with a
``cancel`` callback stop early), the caller gets the cancellation at once, and the
thread runs to completion in the background. Abandoned threads still running are counted
for ``music_capabilities``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import anyio
import anyio.to_thread

from .errors import ToolError
from .schema import ToolContext

MAX_CONCURRENCY_ENV = "SONARE_MCP_MAX_CONCURRENCY"
DEFAULT_MAX_CONCURRENCY = 2

T = TypeVar("T")

_lock = threading.Lock()
_limiter: anyio.CapacityLimiter | None = None
_abandoned_running = 0


def max_concurrency() -> int:
    """The worker limit from ``SONARE_MCP_MAX_CONCURRENCY`` (at least 1)."""
    return max(1, int(os.environ.get(MAX_CONCURRENCY_ENV, DEFAULT_MAX_CONCURRENCY)))


def capacity() -> anyio.CapacityLimiter:
    """The process-wide limiter shared by threads and subprocesses."""
    global _limiter
    with _lock:
        if _limiter is None:
            _limiter = anyio.CapacityLimiter(max_concurrency())
        return _limiter


def abandoned_threads() -> int:
    """Worker threads whose caller was cancelled but which are still running."""
    with _lock:
        return _abandoned_running


def reset() -> None:
    """Drop the limiter so the next use re-reads the environment (tests)."""
    global _limiter
    with _lock:
        _limiter = None


async def run_blocking(
    fn: Callable[..., T], *args: Any, ctx: ToolContext | None, **kwargs: Any
) -> T:
    """Run ``fn(*args, **kwargs)`` in a worker thread under the shared limiter.

    On cancellation ``ctx.cancel_event`` is set and the thread is abandoned (see module
    docstring); exceptions from ``fn`` propagate unchanged.
    """
    global _abandoned_running
    state = {"done": False, "abandoned": False}

    def work() -> T:
        global _abandoned_running
        try:
            return fn(*args, **kwargs)
        finally:
            with _lock:
                state["done"] = True
                if state["abandoned"]:
                    _abandoned_running -= 1

    try:
        return await anyio.to_thread.run_sync(work, limiter=capacity(), abandon_on_cancel=True)
    except anyio.get_cancelled_exc_class():
        if ctx is not None:
            ctx.cancel_event.set()
        with _lock:
            if not state["done"]:
                state["abandoned"] = True
                _abandoned_running += 1
        raise


def thread_progress(
    ctx: ToolContext | None, start: float = 0.0, end: float = 1.0
) -> Callable[[float, str | None], None]:
    """A progress callback for worker threads mapping ``[0, 1]`` onto ``[start, end]``.

    Matches libsonare's ``on_progress(fraction, stage)``; failures to deliver (the call
    was cancelled, no event loop) are ignored so progress never breaks the work.
    """

    def report(fraction: float, message: str | None = None) -> None:
        if ctx is None or ctx.cancelled():
            return
        value = start + (end - start) * min(max(float(fraction), 0.0), 1.0)
        try:
            ctx.progress_from_thread(value, message or None)
        except Exception:
            return

    return report


@dataclass(frozen=True)
class ProcessResult:
    """Exit status and captured output of a finished subprocess."""

    returncode: int
    stdout: bytes
    stderr: bytes


async def run_process(
    cmd: Sequence[str],
    *,
    stdin_bytes: bytes | None = None,
    timeout: float,
    ctx: ToolContext | None,
) -> ProcessResult:
    """Run ``cmd`` under the shared limiter, feeding ``stdin_bytes``; kill it after ``timeout``.

    A timeout raises ``ToolError``; a non-zero exit is returned, not raised. Cancellation
    kills the process and sets ``ctx.cancel_event``.
    """
    tool = ctx.tool if ctx is not None else os.path.basename(cmd[0])
    try:
        async with capacity():
            with anyio.fail_after(timeout):
                done = await anyio.run_process(list(cmd), input=stdin_bytes, check=False)
    except TimeoutError as exc:
        raise ToolError(
            f"{tool}: {os.path.basename(cmd[0])} did not finish within {timeout:g} s and was "
            "stopped. Pass a smaller input."
        ) from exc
    except anyio.get_cancelled_exc_class():
        if ctx is not None:
            ctx.cancel_event.set()
        raise
    except FileNotFoundError as exc:
        raise ToolError(f"{tool}: cannot run {cmd[0]}: not found.") from exc
    return ProcessResult(done.returncode, done.stdout or b"", done.stderr or b"")
