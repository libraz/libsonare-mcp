"""Running blocking library work off the event loop, bounded and cancellable.

Every libsonare / libcantus call runs under one process-wide
``CapacityLimiter`` (``SONARE_MCP_MAX_CONCURRENCY``, default 2). ctypes releases the GIL
during a native call, so calls in worker threads really overlap. On cancellation the
worker thread is abandoned: the call's ``cancel_event`` is set (libsonare APIs with a
``cancel`` callback stop early), the caller gets the cancellation at once, and the
thread runs to completion in the background, writing no file (``paths.cancel_scope``).
Abandoned threads still running are counted for ``music_capabilities``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

import anyio
import anyio.to_thread

from . import paths
from .errors import canceled, env_number
from .schema import ToolContext

MAX_CONCURRENCY_ENV = "SONARE_MCP_MAX_CONCURRENCY"
DEFAULT_MAX_CONCURRENCY = 2

T = TypeVar("T")

_lock = threading.Lock()
_limiter: anyio.CapacityLimiter | None = None
_abandoned_running = 0


def max_concurrency() -> int:
    """The worker limit from ``SONARE_MCP_MAX_CONCURRENCY`` (a whole number, at least 1)."""
    return int(env_number(MAX_CONCURRENCY_ENV, DEFAULT_MAX_CONCURRENCY, minimum=1, integer=True))


def capacity() -> anyio.CapacityLimiter:
    """The process-wide limiter shared by worker threads."""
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
    state = {"started": False, "done": False, "abandoned": False}

    def work() -> T:
        global _abandoned_running
        with _lock:
            state["started"] = True
            # Cancelled after dispatch but before the thread began: it runs abandoned.
            if state["abandoned"]:
                _abandoned_running += 1
        try:
            if ctx is None:
                return fn(*args, **kwargs)
            with paths.cancel_scope(ctx.cancel_event):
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
            state["abandoned"] = True
            # Work still waiting on the limiter never starts and is not counted.
            if state["started"] and not state["done"]:
                _abandoned_running += 1
        raise


def stop_if_canceled(ctx: ToolContext | None) -> None:
    """Raise the cancellation error once ``ctx`` is canceled; for worker loops."""
    if ctx is not None and ctx.cancelled():
        raise canceled(ctx.tool)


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
