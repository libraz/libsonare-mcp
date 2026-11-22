from __future__ import annotations

import inspect
import re

import libcantus

from libsonare_mcp.core import cantus_ops


def _op_name(fn: object) -> str | None:
    """The libcantus op a generated wrapper calls, read from its source."""
    match = re.search(r'runtime\.call\(\s*"([^"]+)"', inspect.getsource(fn))  # type: ignore[arg-type]
    return match.group(1) if match else None


def test_every_cantus_function_exposed_or_excluded() -> None:
    public = set(cantus_ops.public_functions())
    exposed = set(cantus_ops.exposed_ops())
    excluded = set(cantus_ops.EXCLUDED)
    assert not exposed & excluded
    assert exposed | excluded == public
    assert excluded <= public, f"stale exclusions: {sorted(excluded - public)}"
    assert all(cantus_ops.EXCLUDED.values())


def test_exposed_ops_need_no_handles_or_callbacks() -> None:
    flags = {o["name"]: o for o in libcantus.list_ops()}
    functions = cantus_ops.public_functions()
    for name in cantus_ops.exposed_ops():
        assert not name.startswith(("assert_", "create_")), name
        op = _op_name(functions[name])
        assert op in flags, name
        assert not flags[op]["callbacks"] and not flags[op]["handles"], name


def test_some_ops_are_exposed() -> None:
    assert len(cantus_ops.exposed_ops()) > 0


def test_describe() -> None:
    entry = cantus_ops.describe("detect_chord_best")
    assert entry["op"] == "detect_chord_best"
    assert entry["parameters"] == [
        {"name": "pitches", "kind": "positional_only", "required": True},
        {"name": "input", "kind": "keyword_only", "required": False},
        {"name": "bass_pc", "kind": "keyword_only", "required": False},
    ]
    assert isinstance(entry["summary"], str)
    optional = cantus_ops.describe("make_chord")["parameters"]
    assert [p["required"] for p in optional] == [True, True, False]
