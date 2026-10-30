from __future__ import annotations

import sys
import threading
import time

import anyio
import libsonare
import numpy as np
import pytest

from libsonare_mcp.core import jobs
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.schema import ToolContext

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def fresh_limiter():
    jobs.reset()
    yield
    jobs.reset()


def _reverb(samples: np.ndarray) -> int:
    return len(libsonare.mastering_process("effects.reverb.fdn", samples, 48000, None).samples)


async def test_native_calls_overlap() -> None:
    samples = (np.random.default_rng(0).standard_normal(48000 * 60) * 0.1).astype(np.float32)
    ctx = ToolContext(tool="t")
    await jobs.run_blocking(_reverb, samples, ctx=ctx)  # warm-up
    start = time.perf_counter()
    await jobs.run_blocking(_reverb, samples, ctx=ctx)
    single = time.perf_counter() - start

    results: list[int] = []

    async def one() -> None:
        results.append(await jobs.run_blocking(_reverb, samples, ctx=ctx))

    start = time.perf_counter()
    async with anyio.create_task_group() as tg:
        tg.start_soon(one)
        tg.start_soon(one)
    both = time.perf_counter() - start
    assert len(results) == 2
    # Serial execution would take ~2x a single call.
    assert both < 1.5 * single, (single, both)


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


async def test_run_process_feeds_stdin_and_reports_exit() -> None:
    echo = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read().upper())"]
    done = await jobs.run_process(echo, stdin_bytes=b"abc", timeout=30, ctx=None)
    assert done.returncode == 0 and done.stdout == b"ABC"
    fail = [sys.executable, "-c", "import sys; sys.stderr.write('x'); sys.exit(3)"]
    done = await jobs.run_process(fail, timeout=30, ctx=None)
    assert done.returncode == 3 and done.stderr == b"x"


async def test_run_process_timeout_and_missing() -> None:
    slow = [sys.executable, "-c", "import time; time.sleep(5)"]
    with pytest.raises(ToolError, match=r"did not finish within 0\.3 s"):
        await jobs.run_process(slow, timeout=0.3, ctx=ToolContext(tool="theory_call"))
    with pytest.raises(ToolError, match="not found"):
        await jobs.run_process(["/nonexistent/bin/x"], timeout=5, ctx=None)
