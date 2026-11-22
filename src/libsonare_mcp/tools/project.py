"""project_create, project_read, project_edit and project_render over .sonare.json files."""

from __future__ import annotations

from ..core.schema import ToolDef

NAMING_ALLOW: dict[str, str] = {}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return []
