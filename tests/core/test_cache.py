from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from libsonare import _ffi

from libsonare_mcp.core import cache


@pytest.fixture(autouse=True)
def fresh_singletons():
    cache.reset()
    yield
    cache.reset()


def test_file_key_changes_with_mtime_and_size(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    first = cache.file_key(f)
    assert first[0] == os.path.realpath(f)
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    second = cache.file_key(f)
    assert second != first
    f.write_bytes(b"abcd")
    assert cache.file_key(f)[2] == 4


def test_file_key_resolves_symlinks(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"x")
    link = tmp_path / "b.bin"
    link.symlink_to(f)
    assert cache.file_key(link) == cache.file_key(f)


def test_decode_cache_evicts_by_bytes_lru() -> None:
    c: cache.DecodeCache[str] = cache.DecodeCache(budget_bytes=100)
    c.put("a", "A", 40)
    c.put("b", "B", 40)
    assert c.get("a") == "A"  # a is now most recent
    c.put("c", "C", 40)  # evicts b
    assert c.get("b") is None
    assert c.get("a") == "A" and c.get("c") == "C"
    assert c.stats() == {"entries": 2, "bytes": 80, "budget": 100}
    c.put("huge", "H", 101)
    assert c.get("huge") is None
    c.put("a", "A2", 10)
    assert c.get("a") == "A2" and c.stats()["bytes"] == 50


def test_decode_cache_budget_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cache.CACHE_MB_ENV, "2")
    assert cache.decode_cache().budget_bytes == 2 * 1024 * 1024
    assert cache.decode_cache() is cache.decode_cache()


def test_decode_cache_default_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cache.CACHE_MB_ENV, raising=False)
    assert cache.decode_cache().budget_bytes == 1024 * 1024 * 1024


def test_analysis_cache_computes_once_per_key() -> None:
    c = cache.AnalysisCache(max_entries=3)
    calls: list[int] = []

    def compute() -> int:
        calls.append(1)
        return len(calls)

    key = ("/x.wav", 1, 2)
    assert c.get_or_compute(key, "tempo", {"a": 1, "b": 2}, None, compute) == 1
    assert c.get_or_compute(key, "tempo", {"b": 2, "a": 1}, None, compute) == 1
    assert c.get_or_compute(key, "tempo", {"a": 1, "b": 2}, (0.0, 1.0), compute) == 2
    assert c.get_or_compute(key, "key", {"a": 1, "b": 2}, None, compute) == 3
    assert c.get_or_compute(("/x.wav", 9, 2), "tempo", {"a": 1, "b": 2}, None, compute) == 4
    assert c.stats() == {"entries": 3, "limit": 3}
    # The oldest entry was evicted.
    assert c.get_or_compute(key, "tempo", {"a": 1, "b": 2}, None, compute) == 5


def test_analysis_cache_bypass_and_errors() -> None:
    c = cache.AnalysisCache()
    assert c.get_or_compute(None, "f", None, None, lambda: 1) == 1
    assert c.stats()["entries"] == 0

    def boom() -> int:
        raise ValueError("no")

    with pytest.raises(ValueError):
        c.get_or_compute(("k", 1, 1), "f", None, None, boom)
    assert c.stats()["entries"] == 0


def test_analysis_key_includes_library_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    key = cache.AnalysisCache.make_key(("/x.wav", 1, 2), "tempo", None, None)
    assert cache.library_key() in key
    mtime_ns, abi = cache.library_key()
    assert mtime_ns > 0 and abi == _ffi.EXPECTED_ABI_VERSION

    monkeypatch.setattr(cache, "library_key", lambda: (mtime_ns + 1, abi))
    assert cache.AnalysisCache.make_key(("/x.wav", 1, 2), "tempo", None, None) != key


def test_normalize_args_handles_numpy_and_models() -> None:
    from libsonare_mcp.core.timefmt import TimeRange

    text = cache.normalize_args(
        {
            "z": np.float32(1.5),
            "a": np.arange(2),
            "r": TimeRange(start_sec=0, end_sec=1),
            "p": Path("/a"),
        }
    )
    assert text == '{"a":[0,1],"p":"/a","r":{"end_sec":1.0,"start_sec":0.0},"z":1.5}'
    with pytest.raises(TypeError):
        cache.normalize_args({"o": object()})


def test_caches_are_thread_safe() -> None:
    d: cache.DecodeCache[int] = cache.DecodeCache(budget_bytes=1000)
    a = cache.AnalysisCache(max_entries=50)

    def work(i: int) -> None:
        for j in range(200):
            d.put((i, j), j, 7)
            d.get((i, j - 1))
            a.get_or_compute(("k", i, j), "f", {"j": j}, None, lambda j=j: j)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(4)))
    stats = d.stats()
    assert stats["bytes"] <= 1000 and stats["bytes"] == stats["entries"] * 7
    assert a.stats()["entries"] == 50
