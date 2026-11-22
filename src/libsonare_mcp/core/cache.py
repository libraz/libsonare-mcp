"""Process-wide caches: decoded audio by file identity and analysis results by call.

Keys start with ``(realpath, mtime_ns, size)``, so an edited file gets a new key and
nothing needs invalidating. Analysis keys also carry the identity of the loaded libsonare
library, so results computed by a rebuilt library are never served.
Both caches are LRU and lock-guarded, so worker threads may use them freely.
A value is computed outside the lock: two concurrent misses on one key both compute and the
later result wins. Cached values are shared; callers must not mutate them.
"""

from __future__ import annotations

import functools
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
from libsonare import _ffi
from pydantic import BaseModel

CACHE_MB_ENV = "SONARE_MCP_CACHE_MB"
DEFAULT_CACHE_MB = 1024
ANALYSIS_ENTRIES = 512

FileKey = tuple[str, int, int]
LibraryKey = tuple[int, int]
V = TypeVar("V")
R = TypeVar("R")


def file_key(path: Path) -> FileKey:
    """The identity of a file's current content: ``(realpath, mtime_ns, size)``."""
    real = os.path.realpath(path)
    st = os.stat(real)
    return (real, st.st_mtime_ns, st.st_size)


@functools.cache
def library_key() -> LibraryKey:
    """The identity of the loaded libsonare: its library file's ``mtime_ns`` and ABI version."""
    return (os.stat(_ffi.resolved_library_path()).st_mtime_ns, _ffi.EXPECTED_ABI_VERSION)


class DecodeCache(Generic[V]):
    """An LRU of decoded values bounded by their total size in bytes."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = budget_bytes
        self._items: OrderedDict[Hashable, tuple[V, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> V | None:
        """The cached value for ``key`` (marked most recently used), or ``None``."""
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            self._items.move_to_end(key)
            return item[0]

    def put(self, key: Hashable, value: V, nbytes: int) -> None:
        """Store ``value``; evict least recently used entries to stay inside the budget.

        A value larger than the whole budget is not stored.
        """
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            if nbytes > self.budget_bytes:
                return
            self._items[key] = (value, nbytes)
            self._bytes += nbytes
            while self._bytes > self.budget_bytes:
                _, (_, evicted) = self._items.popitem(last=False)
                self._bytes -= evicted

    def clear(self) -> None:
        """Drop every entry."""
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> dict[str, int]:
        """Entry count, bytes held and the byte budget."""
        with self._lock:
            return {"entries": len(self._items), "bytes": self._bytes, "budget": self.budget_bytes}


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(value, key=repr)
    raise TypeError(f"cannot normalize {type(value).__name__} into a cache key")


def normalize_args(args: Mapping[str, Any] | BaseModel | None) -> str:
    """Canonical JSON of call arguments (sorted keys, compact) for use in a cache key."""
    if isinstance(args, BaseModel):
        args = args.model_dump(mode="json")
    return json.dumps(
        args or {}, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=True
    )


AnalysisKey = tuple[Hashable, LibraryKey, str, str, tuple[float, float] | None]


class AnalysisCache:
    """An LRU of analysis results keyed by (audio key, library, function, args, range)."""

    def __init__(self, max_entries: int = ANALYSIS_ENTRIES) -> None:
        self.max_entries = max_entries
        self._items: OrderedDict[AnalysisKey, Any] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def make_key(
        audio_key: Hashable,
        function: str,
        args: Mapping[str, Any] | BaseModel | None = None,
        window: tuple[float, float] | None = None,
    ) -> AnalysisKey:
        """Build the key for one analysis call."""
        return (audio_key, library_key(), function, normalize_args(args), window)

    def get_or_compute(
        self,
        audio_key: Hashable,
        function: str,
        args: Mapping[str, Any] | BaseModel | None,
        window: tuple[float, float] | None,
        compute: Callable[[], R],
    ) -> R:
        """Return the cached result, or run ``compute`` (outside the lock) and cache it.

        ``audio_key`` of ``None`` (audio that came from no file) bypasses the cache.
        Exceptions from ``compute`` propagate and nothing is cached.
        """
        if audio_key is None:
            return compute()
        key = self.make_key(audio_key, function, args, window)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        value = compute()
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return value

    def clear(self) -> None:
        """Drop every entry."""
        with self._lock:
            self._items.clear()

    def stats(self) -> dict[str, int]:
        """Entry count and the entry limit."""
        with self._lock:
            return {"entries": len(self._items), "limit": self.max_entries}


_singleton_lock = threading.Lock()
_decode: DecodeCache[Any] | None = None
_analysis: AnalysisCache | None = None


def cache_budget_bytes() -> int:
    """The decode cache budget from ``SONARE_MCP_CACHE_MB`` (MiB)."""
    return int(float(os.environ.get(CACHE_MB_ENV, DEFAULT_CACHE_MB)) * 1024 * 1024)


def decode_cache() -> DecodeCache[Any]:
    """The process-wide decode cache, created on first use."""
    global _decode
    with _singleton_lock:
        if _decode is None:
            _decode = DecodeCache(cache_budget_bytes())
        return _decode


def analysis_cache() -> AnalysisCache:
    """The process-wide analysis cache, created on first use."""
    global _analysis
    with _singleton_lock:
        if _analysis is None:
            _analysis = AnalysisCache()
        return _analysis


def reset() -> None:
    """Discard both singletons (the next use re-reads the environment)."""
    global _decode, _analysis
    with _singleton_lock:
        _decode = None
        _analysis = None
