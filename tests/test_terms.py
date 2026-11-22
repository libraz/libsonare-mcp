"""Terms the published text must not use, checked against one table.

The published text is every string in the tool definitions and the server instructions,
every string literal under src/ other than module and function docstrings (error texts,
summaries, warnings, progress messages), and the docs and READMEs. Only prose is checked:
code spans, fenced code, link targets and the identifiers in ``IDENTIFIERS`` are removed
first, so an identifier that follows libsonare's own name for an operation stays allowed.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from libsonare_mcp.server import INSTRUCTIONS, collect_tools, input_schema

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "libsonare_mcp"

# Names fixed by libsonare's public API (auto_tune, AutoTuneResult) and this server's
# spelling of them under its own conventions.
IDENTIFIERS = ("auto_tune", "autoTune", "AutoTuneOptions", "AutoTuneResult")


@dataclass(frozen=True)
class Term:
    name: str
    pattern: re.Pattern[str]
    use: str
    english: bool
    japanese: bool


def _words(*stems: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(stems) + r")", re.IGNORECASE)


TERMS = (
    Term(
        "product name",
        re.compile(r"auto-?tune|オートチューン", re.IGNORECASE),
        "pitch correction / ピッチ補正",
        english=True,
        japanese=True,
    ),
    Term("HPSS pair", re.compile("調波成分"), "倍音成分 / 打撃成分", english=False, japanese=True),
    Term(
        "US spelling",
        _words(
            r"analys(?:e|ed|ing)\b",
            r"cancell(?:ed|ing)\b",
            r"centres?\b",
            r"metres?\b",
            "neighbour",
            r"normalis(?:e|ed|es|ing|ation)",
            "colour",
            "recognis",
            r"labell(?:ed|ing)",
            "behaviour",
            "favour",
            "honour",
            r"grey\b",
            r"catalogue\b",
            r"licence\b",
            "artefact",
            "summaris",
            "optimis",
            "initialis",
            "serialis",
            "minimis",
            "maximis",
            "organis",
            "prioritis",
            "utilis",
            "whilst",
            "amongst",
        ),
        "the US spelling",
        english=True,
        japanese=False,
    ),
)

_CODE = re.compile(r"```.*?```|`[^`\n]*`|\]\([^)\n]*\)", re.DOTALL)
_IDENT = re.compile(r"\b(?:" + "|".join(IDENTIFIERS) + r")\b")


def prose(text: str) -> str:
    """``text`` with code spans, fenced code, link targets and the allowed identifiers removed."""
    return _IDENT.sub(" ", _CODE.sub(" ", text))


def _schema_strings(node: Any, where: str) -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _schema_strings(value, f"{where}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _schema_strings(value, f"{where}[{i}]")
    elif isinstance(node, str):
        yield where, node


def definition_strings() -> Iterator[tuple[str, str]]:
    """(where, text) for the server instructions and every string in every tool definition."""
    yield "instructions", INSTRUCTIONS
    for tool in collect_tools():
        yield f"{tool.name}.title", tool.title
        yield f"{tool.name}.description", tool.description
        yield from _schema_strings(input_schema(tool), f"{tool.name}.input_schema")


def source_strings() -> Iterator[tuple[str, str]]:
    """(file:line, text) for string literals under src/ other than module/function docstrings."""
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text())
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
            ):
                yield f"{path.relative_to(ROOT)}:{node.lineno}", node.value


def _doc_strings(paths: list[Path]) -> Iterator[tuple[str, str]]:
    for path in paths:
        for i, line in enumerate(prose(path.read_text()).splitlines(), 1):
            yield f"{path.relative_to(ROOT)}:{i}", line


def english_docs() -> list[Path]:
    return [ROOT / "README.md", *sorted((ROOT / "docs" / "en").rglob("*.md"))]


def japanese_docs() -> list[Path]:
    return [ROOT / "README_ja.md", *sorted((ROOT / "docs" / "ja").rglob("*.md"))]


def violations(term: Term, items: Iterator[tuple[str, str]]) -> list[str]:
    found = []
    for where, text in items:
        for match in term.pattern.finditer(prose(text)):
            found.append(f"{where}: {match.group(0)!r} (use {term.use})")
    return found


@pytest.mark.parametrize("term", [t for t in TERMS if t.english], ids=lambda t: t.name)
def test_tool_definitions_avoid(term: Term) -> None:
    assert not (bad := violations(term, definition_strings())), "\n".join(bad)


@pytest.mark.parametrize("term", [t for t in TERMS if t.english], ids=lambda t: t.name)
def test_published_source_strings_avoid(term: Term) -> None:
    assert not (bad := violations(term, source_strings())), "\n".join(bad)


@pytest.mark.parametrize("term", [t for t in TERMS if t.english], ids=lambda t: t.name)
def test_english_docs_avoid(term: Term) -> None:
    assert not (bad := violations(term, _doc_strings(english_docs()))), "\n".join(bad)


@pytest.mark.parametrize("term", [t for t in TERMS if t.japanese], ids=lambda t: t.name)
def test_japanese_docs_avoid(term: Term) -> None:
    assert not (bad := violations(term, _doc_strings(japanese_docs()))), "\n".join(bad)


def test_the_checker_reads_prose_and_skips_code_and_identifiers() -> None:
    product, _, spelling = TERMS
    assert violations(product, iter([("x", "Auto-Tune the take")]))
    assert not violations(product, iter([("x", "mode 'autoTune', `autotune`, auto_tune")]))
    assert violations(spelling, iter([("x", "the analysed range was cancelled")]))
    assert not violations(spelling, iter([("x", "two analyses, ```\ncolour\n```")]))
