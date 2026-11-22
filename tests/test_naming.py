"""Every tool module's input schemas and smoke responses follow the naming rules."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

import naming
from selection import select_ids

pytestmark = pytest.mark.anyio

TOOLS_DIR = Path(__file__).resolve().parents[1] / "src" / "libsonare_mcp" / "tools"
MODULES = {
    f"tools_{p.stem}": f"libsonare_mcp.tools.{p.stem}"
    for p in sorted(TOOLS_DIR.glob("*.py"))
    if p.stem != "__init__"
}
DETAILS = ("concise", "full")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "module_name" in metafunc.fixturenames:
        ids = select_ids(metafunc.config, list(MODULES))
        metafunc.parametrize("module_name", [MODULES[i] for i in ids], ids=ids)


async def test_tool_module_naming(module_name: str, fx, call_tool) -> None:
    from libsonare_mcp.server import build_server

    module = importlib.import_module(module_name)
    allow: dict[str, str] = getattr(module, "NAMING_ALLOW", {})
    tools = module.tools()
    if not tools:
        pytest.skip(f"{module_name} defines no tools")
    server = build_server(modules=(module_name,))
    violations: list[str] = []
    for tool in tools:
        violations += naming.check_input_schema(
            tool.name, tool.input_model.model_json_schema(), allow
        )
        if "detail" not in tool.input_model.model_fields:
            violations.append(
                f"{tool.name}: input model has no 'detail'; derive it from DetailArgs"
            )
            continue
        arguments = tool.budget_probe(fx)
        for detail in DETAILS:
            data, result = await call_tool(
                tool.name, {**arguments, "detail": detail}, server=server
            )
            if result.is_error:
                violations.append(f"{tool.name} [{detail}]: budget probe failed: {data}")
            elif not isinstance(data, dict):
                violations.append(f"{tool.name} [{detail}]: response is not a JSON object")
            else:
                violations += naming.check_response(tool.name, data, allow)
    assert not violations, "\n".join(dict.fromkeys(violations))
