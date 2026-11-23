from __future__ import annotations

import functools
import sys
import threading
import time

import anyio
import libsonare
import numpy as np
import pytest

from libsonare_mcp.core import jobs
from libsonare_mcp.core.schema import ToolContext

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def fresh_limiter():
    jobs.reset()
    yield
    jobs.reset()


def _resample(samples: np.ndarray) -> int:
    return len(libsonare.resample(samples, 48000, 44100))


async def test_native_calls_overlap() -> None:
    """Short native calls complete while a long one is in flight, so the GIL is released."""
    long_samples = (np.random.default_rng(0).standard_normal(48000 * 240) * 0.1).astype(np.float32)
    short_samples = long_samples[:4800].copy()
    ctx = ToolContext(tool="t")
    ready = threading.Barrier(2, timeout=30)
    long_done = threading.Event()
    span: list[tuple[float, float]] = []
    finished: list[float] = []

    def long_call() -> None:
        ready.wait()
        entered = time.perf_counter()
        _resample(long_samples)
        span.append((entered, time.perf_counter()))
        long_done.set()

    def short_calls() -> None:
        ready.wait()
        while not long_done.is_set():
            _resample(short_samples)
            finished.append(time.perf_counter())

    async with anyio.create_task_group() as tg:
        tg.start_soon(functools.partial(jobs.run_blocking, long_call, ctx=ctx))
        tg.start_soon(functools.partial(jobs.run_blocking, short_calls, ctx=ctx))
    # The margin excludes the thread switches at either end of the long call.
    (entered, left), margin = span[0], 2 * sys.getswitchinterval()
    inside = [t for t in finished if entered + margin < t < left - margin]
    assert inside, (span, len(finished))


async def test_limiter_caps_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jobs.MAX_CONCURRENCY_ENV, "2")
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def work() -> None:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.1)
        with lock:
            state["now"] -= 1

    async with anyio.create_task_group() as tg:
        for _ in range(5):
            tg.start_soon(lambda: jobs.run_blocking(work, ctx=None))
    assert state["peak"] == 2
    assert jobs.capacity().total_tokens == 2


async def test_kwargs_and_exceptions_pass_through() -> None:
    assert await jobs.run_blocking(lambda a, *, b: a + b, 1, b=2, ctx=None) == 3

    def boom() -> None:
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        await jobs.run_blocking(boom, ctx=None)
    assert jobs.abandoned_threads() == 0


async def test_cancel_sets_event_and_counts_abandoned_thread() -> None:
    ctx = ToolContext(tool="t")
    started = threading.Event()
    release = threading.Event()

    def work() -> str:
        started.set()
        release.wait(5)
        return "done"

    with anyio.move_on_after(5) as scope:
        async with anyio.create_task_group() as tg:

            async def run() -> None:
                await jobs.run_blocking(work, ctx=ctx)

            tg.start_soon(run)
            await anyio.to_thread.run_sync(started.wait)
            tg.cancel_scope.cancel()
    assert not scope.cancelled_caught
    assert ctx.cancel_event.is_set()
    assert jobs.abandoned_threads() == 1
    release.set()
    with anyio.fail_after(5):
        while jobs.abandoned_threads():
            await anyio.sleep(0.01)


async def test_thread_progress_maps_into_span() -> None:
    seen: list[tuple[float, str | None]] = []

    async def progress(value: float, total: float | None, message: str | None) -> None:
        seen.append((value, message))

    ctx = ToolContext(tool="t", _progress=progress)
    report = jobs.thread_progress(ctx, 0.5, 1.0)

    def work() -> None:
        report(0.0, "decode")
        report(0.5, None)
        report(2.0, "done")

    await jobs.run_blocking(work, ctx=ctx)
    assert seen == [(0.5, "decode"), (0.75, None), (1.0, "done")]
    jobs.thread_progress(None)(0.5, None)  # no context: a no-op


async def test_call_cancelled_while_queued_is_not_counted_as_abandoned(monkeypatch) -> None:
    monkeypatch.setenv(jobs.MAX_CONCURRENCY_ENV, "1")
    jobs.reset()
    release = threading.Event()
    started = threading.Event()

    def blocker() -> None:
        started.set()
        release.wait(10)

    async with anyio.create_task_group() as tg:
        tg.start_soon(functools.partial(jobs.run_blocking, blocker, ctx=ToolContext(tool="t")))
        while not started.is_set():
            await anyio.sleep(0.01)
        with anyio.CancelScope() as scope:

            async def queued() -> None:
                await jobs.run_blocking(lambda: None, ctx=ToolContext(tool="t"))

            async def cancel_soon() -> None:
                await anyio.sleep(0.1)
                scope.cancel()

            tg.start_soon(cancel_soon)
            await queued()
        assert jobs.abandoned_threads() == 0
        release.set()
    assert jobs.abandoned_threads() == 0
