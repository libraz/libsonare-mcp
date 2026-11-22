"""A chain is checked against the processor form it runs: audio_process without automation
and audio_repair run the offline form, audio_process with automation the realtime form.

The cases come from the capability catalog at run time, so a key or choice that a new
core declares for one form only is covered without editing this file.
"""

from __future__ import annotations

from typing import Any

import libsonare
import pytest

from libsonare_mcp.core import catalog

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.process", "libsonare_mcp.tools.meta")

FORMS = ("realtime", "offline")
# The automated step that makes a chain run the realtime form.
AUTOMATED = {"processor": "utility.gain", "params": {}}
LANE = {"processor_index": 0, "param": "levelDb", "points": [{"time_sec": 0, "value": 0}]}


def _form_params(entry: Any, form: str) -> dict[str, Any]:
    if form == "offline" and entry.offline_params:
        return {p.name: p for p in entry.offline_params}
    return {p.name: p for p in entry.params}


def _value(param: Any) -> Any:
    if param.default is not None:
        return param.default
    return "x" if param.type == "string" else 0


def _cases() -> list[tuple[str, str, dict[str, Any], str]]:
    """(processor, form that runs, params, token the refusal names) for one-form tokens."""
    cases = []
    for entry in libsonare.capability_catalog().processors:
        if entry.kind == "pair":
            continue
        if "realtime" not in entry.forms:
            cases.append((entry.id, "realtime", {}, "no realtime form"))
            continue
        for has, lacks in (FORMS, FORMS[::-1]):
            own, other = _form_params(entry, has), _form_params(entry, lacks)
            for name, param in own.items():
                if name not in other:
                    cases.append((entry.id, lacks, {name: _value(param)}, f"'{name}'"))
                    continue
                theirs = {c.name for c in other[name].choices or ()}
                for choice in param.choices or ():
                    if choice.name not in theirs:
                        cases.append((entry.id, lacks, {name: choice.name}, f"'{choice.name}'"))
    return cases


CASES = _cases()


def test_the_catalog_declares_one_form_tokens() -> None:
    assert {c[1] for c in CASES} == set(FORMS), CASES


@pytest.mark.parametrize(
    ("processor", "form", "params", "token"), CASES, ids=[f"{c[0]}-{c[1]}-{c[3]}" for c in CASES]
)
async def test_a_token_of_the_other_form_is_refused_by_name(
    processor: str, form: str, params: dict[str, Any], token: str, fx, call_tool, module_server
) -> None:
    step = {"processor": processor, "params": params}
    arguments: dict[str, Any] = {"path": str(fx.song_am), "dry_run": True}
    if form == "realtime":
        arguments |= {"chain": [AUTOMATED, step], "automation": [LANE]}
    else:
        arguments["chain"] = [step]
    text, result = await call_tool("audio_process", arguments, server=module_server)
    assert result.is_error is True
    assert token in text and f"this call runs the {form} form" in text, text


@pytest.mark.parametrize("form", FORMS)
async def test_the_result_names_the_form_that_ran(form: str, fx, call_tool, module_server) -> None:
    arguments: dict[str, Any] = {"path": str(fx.song_am), "dry_run": True, "chain": [AUTOMATED]}
    if form == "realtime":
        arguments["automation"] = [LANE]
    data, result = await call_tool("audio_process", arguments, server=module_server)
    assert result.is_error is False, data
    assert data["form"] == form


def test_processor_detail_lists_the_params_of_each_form() -> None:
    for entry in libsonare.capability_catalog().processors:
        detail = catalog.lookup("t", "processor", entry.id)
        assert detail["forms"] == list(entry.forms)
        assert set(detail["params"]) == set(entry.forms)
        for form in entry.forms:
            names = [p["name"] for p in detail["params"][form]]
            assert names == list(_form_params(entry, form)), (entry.id, form)
