"""Score-based test inputs built through ``core.score``; filled in with that module."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

GENERATORS: dict[str, Callable[[Path], Path]] = {}
