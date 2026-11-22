"""Per-module servers: a tool test builds a server over its own tool modules only."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def module_server(request: pytest.FixtureRequest) -> Any:
    """``build_server(modules=MODULES)``, with ``MODULES`` taken from the requesting module."""
    from libsonare_mcp.server import build_server

    modules = getattr(request.module, "MODULES", None)
    if not modules:
        raise pytest.UsageError(
            f"{request.module.__name__} uses module_server but defines no MODULES tuple"
        )
    return build_server(modules=tuple(modules))
