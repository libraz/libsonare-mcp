"""Every libsonare name, keyword and error pattern in src checked against the installed core.

Each src file is one case, id ``pkg_<stem>`` for files directly in the package and
``<dir>_<stem>`` otherwise. A case checks, by AST:

1. every ``libsonare`` module, ``from libsonare... import`` name and attribute chain exists,
   and every keyword passed to one of them is a parameter of its signature;
2. every ``x.member(kw=...)`` whose member is a libsonare class member name accepts ``kw``
   on at least one class that has that member;
3. under core/ and tools/, a ``try`` whose body calls a libsonare name does not catch
   ValueError, TypeError, Exception, BaseException or everything;
4. core/project.py and tools/project.py never parse JSON themselves.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import libsonare
import pytest

from selection import select_ids

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "libsonare_mcp"
ROOT = "libsonare"
PROJECT_FILES = ("core/project.py", "tools/project.py")
EXCEPT_BAN_DIRS = ("core", "tools")
BANNED_CATCHES = frozenset({"ValueError", "TypeError", "Exception", "BaseException"})
JSON_PARSERS = frozenset({"loads", "load"})
CONTAINER_METHODS = frozenset(
    name for t in (list, dict, set, frozenset, tuple, str, bytes) for name in dir(t)
)


def _case_id(relative: Path) -> str:
    if len(relative.parts) == 1:
        return f"pkg_{relative.stem}"
    return f"{'_'.join(relative.parts[:-1])}_{relative.stem}"


def _cases() -> dict[str, Path]:
    cases = {_case_id(p.relative_to(PACKAGE)): p for p in sorted(PACKAGE.rglob("*.py"))}
    for relative in PROJECT_FILES:
        cases.setdefault(_case_id(Path(relative)), PACKAGE / relative)
    return dict(sorted(cases.items()))


CASES = _cases()


@dataclass(frozen=True)
class Ref:
    """A dotted libsonare name used at ``line``, with the keywords a call passed it."""

    dotted: str
    line: int
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemberCall:
    """``x.member(kw=...)`` on a receiver that is not a resolved libsonare name."""

    member: str
    line: int
    keywords: tuple[str, ...]


@dataclass
class Usage:
    """What one src file uses from libsonare."""

    refs: list[Ref] = field(default_factory=list)
    member_calls: list[MemberCall] = field(default_factory=list)
    banned_excepts: list[str] = field(default_factory=list)
    json_parses: list[int] = field(default_factory=list)


def _is_core_module(name: str | None) -> bool:
    return name is not None and (name == ROOT or name.startswith(f"{ROOT}."))


def _chain(node: ast.expr) -> tuple[str, list[str]] | None:
    attrs: list[str] = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return node.id, attrs[::-1]
    return None


def _root(node: ast.expr) -> str | None:
    """The name an expression of calls, attributes and subscripts starts from."""
    while isinstance(node, ast.Call | ast.Attribute | ast.Subscript):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _caught_names(handler: ast.ExceptHandler) -> list[str]:
    if handler.type is None:
        return ["<bare except>"]
    nodes = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    names = [n.attr if isinstance(n, ast.Attribute) else getattr(n, "id", "") for n in nodes]
    return [n for n in names if n in BANNED_CATCHES]


class _Collector(ast.NodeVisitor):
    def __init__(self, aliases: dict[str, str], foreign: set[str], json_names: set[str]) -> None:
        self.aliases = aliases
        self.foreign = foreign
        self.json_names = json_names
        self.usage = Usage()

    def _dotted(self, node: ast.expr) -> str | None:
        chain = _chain(node)
        if chain is None or chain[0] not in self.aliases:
            return None
        return ".".join([self.aliases[chain[0]], *chain[1]])

    def visit_Call(self, node: ast.Call) -> None:
        keywords = tuple(k.arg for k in node.keywords if k.arg is not None)
        chain = _chain(node.func)
        if chain and (
            (chain[0] in self.json_names and not chain[1])
            or (chain[0] == "json" and chain[1] and chain[1][-1] in JSON_PARSERS)
        ):
            self.usage.json_parses.append(node.lineno)
        dotted = self._dotted(node.func)
        if dotted is not None:
            self.usage.refs.append(Ref(dotted, node.lineno, keywords))
            for child in [*node.args, *(k.value for k in node.keywords)]:
                self.visit(child)
            return
        if (
            isinstance(node.func, ast.Attribute)
            and keywords
            and node.func.attr not in CONTAINER_METHODS
            and not (chain and chain[0] in self.foreign)
        ):
            self.usage.member_calls.append(MemberCall(node.func.attr, node.lineno, keywords))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = self._dotted(node)
        if dotted is not None:
            self.usage.refs.append(Ref(dotted, node.lineno))
            return
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._check_try(node)
        self.generic_visit(node)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._check_try(node)
        self.generic_visit(node)

    def _check_try(self, node: ast.Try | ast.TryStar) -> None:
        calls_core = any(
            isinstance(n, ast.Call) and self._dotted(n.func) is not None
            for stmt in node.body
            for n in ast.walk(stmt)
        )
        if not calls_core:
            return
        for handler in node.handlers:
            for name in _caught_names(handler):
                self.usage.banned_excepts.append(
                    f"line {handler.lineno}: except {name} around a libsonare call (line "
                    f"{node.lineno}); catch SonareError or a narrower type"
                )


def collect(source: str) -> Usage:
    """Parse ``source`` and gather its libsonare names, member calls, excepts and parses."""
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    foreign: set[str] = set()
    json_names: set[str] = set()
    imports: list[Ref] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_core_module(alias.name):
                    if alias.asname:
                        aliases[alias.asname] = alias.name
                    else:
                        aliases[ROOT] = ROOT
                    imports.append(Ref(alias.name, node.lineno))
                else:
                    foreign.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and _is_core_module(node.module):
                for alias in node.names:
                    dotted = f"{node.module}.{alias.name}"
                    aliases[alias.asname or alias.name] = dotted
                    imports.append(Ref(dotted, node.lineno))
            else:
                for alias in node.names:
                    foreign.add(alias.asname or alias.name)
                    if node.module == "json" and alias.name in JSON_PARSERS:
                        json_names.add(alias.asname or alias.name)
    # A local bound from a non-libsonare import is that library's object (pyright checks
    # typed receivers), so its member calls are not libsonare's.
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if _root(node.value) in foreign:
                foreign.update(t.id for t in targets if isinstance(t, ast.Name))
    collector = _Collector(aliases, foreign, json_names)
    collector.visit(tree)
    collector.usage.refs[:0] = imports
    return collector.usage


_MISSING = object()


def resolve(dotted: str) -> Any:
    """The object ``dotted`` names in the installed libsonare, or ``_MISSING``."""
    parts = dotted.split(".")
    obj: Any = importlib.import_module(parts[0])
    for part in parts[1:]:
        nxt = getattr(obj, part, _MISSING)
        if nxt is _MISSING and inspect.ismodule(obj):
            try:
                nxt = importlib.import_module(f"{obj.__name__}.{part}")
            except ImportError:
                nxt = _MISSING
        if nxt is _MISSING:
            return _MISSING
        obj = nxt
    return obj


def _accepts(target: Any, keyword: str) -> bool | None:
    """Whether ``target``'s signature takes ``keyword``; None when it has no signature."""
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    for param in signature.parameters.values():
        if param.kind is param.VAR_KEYWORD:
            return True
        if param.name == keyword and param.kind is not param.POSITIONAL_ONLY:
            return True
    return False


def _core_classes() -> Iterator[type]:
    seen: set[int] = set()
    namespaces: list[Any] = [libsonare]
    namespaces += [
        v for k, v in vars(libsonare).items() if inspect.ismodule(v) and _is_core_module(v.__name__)
    ]
    for namespace in namespaces:
        for value in vars(namespace).values():
            if (
                inspect.isclass(value)
                and _is_core_module(value.__module__)
                and id(value) not in seen
            ):
                seen.add(id(value))
                yield value


def core_members() -> dict[str, list[Any]]:
    """Public callable member name -> the members of that name across libsonare classes."""
    members: dict[str, list[Any]] = {}
    for cls in _core_classes():
        for name in dir(cls):
            if name.startswith("_"):
                continue
            raw = inspect.getattr_static(cls, name, None)
            if isinstance(raw, staticmethod | classmethod) or inspect.isfunction(raw):
                members.setdefault(name, []).append(getattr(cls, name))
    return members


def check(usage: Usage) -> list[str]:
    """Violations of checks 1 and 2 for ``usage`` against the installed libsonare."""
    violations: list[str] = []
    for ref in usage.refs:
        target = resolve(ref.dotted)
        if target is _MISSING:
            violations.append(f"line {ref.line}: {ref.dotted} does not exist in libsonare")
            continue
        for keyword in ref.keywords:
            if _accepts(target, keyword) is False:
                violations.append(f"line {ref.line}: {ref.dotted}() takes no keyword {keyword!r}")
    members = core_members()
    for call in usage.member_calls:
        candidates = members.get(call.member)
        if not candidates:
            continue
        for keyword in call.keywords:
            verdicts = [_accepts(c, keyword) for c in candidates]
            if all(v is False for v in verdicts):
                violations.append(
                    f"line {call.line}: no libsonare class's .{call.member}() takes keyword "
                    f"{keyword!r}"
                )
    return violations


def file_violations(path: Path, source: str) -> list[str]:
    """Every contract violation of the src file at ``path`` with content ``source``."""
    relative = path.relative_to(PACKAGE)
    usage = collect(source)
    violations = check(usage)
    if relative.parts[0] in EXCEPT_BAN_DIRS:
        violations += usage.banned_excepts
    if relative.as_posix() in PROJECT_FILES:
        violations += [
            f"line {line}: parses JSON itself; read the project through libsonare's Project"
            for line in usage.json_parses
        ]
    return violations


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case" in metafunc.fixturenames:
        ids = select_ids(metafunc.config, list(CASES))
        metafunc.parametrize("case", ids, ids=ids)


def test_src_file_matches_core(case: str) -> None:
    path = CASES[case]
    if not path.exists():
        pytest.skip(f"{path.relative_to(PACKAGE)} does not exist")
    violations = file_violations(path, path.read_text(encoding="utf-8"))
    assert not violations, f"{path.relative_to(PACKAGE)}:\n" + "\n".join(violations)


def _core_usage() -> dict[Path, Usage]:
    return {
        path: collect(path.read_text(encoding="utf-8"))
        for case, path in CASES.items()
        if not case.startswith("pkg_") and path.exists()
    }


def test_total_collected_names_is_not_zero() -> None:
    total = sum(len(u.refs) + len(u.member_calls) for u in _core_usage().values())
    assert total > 0, "no libsonare name was collected from core/ and tools/"


def test_self_check_reports_a_deleted_name_and_a_renamed_keyword(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usages = _core_usage()
    named = next(
        (path, ref)
        for path, usage in usages.items()
        for ref in usage.refs
        if ref.dotted.count(".") >= 1
        and not inspect.ismodule(vars(libsonare).get(ref.dotted.split(".")[1], libsonare))
    )
    keyworded = next(
        (path, ref, ref.keywords[0], resolve(ref.dotted))
        for path, usage in usages.items()
        for ref in usage.refs
        if ref.keywords and inspect.isfunction(resolve(ref.dotted))
    )

    name_path, name_ref = named
    deleted = name_ref.dotted.split(".")[1]
    with monkeypatch.context() as patch:
        patch.delattr(libsonare, deleted)
        reported = file_violations(name_path, name_path.read_text(encoding="utf-8"))
    assert any(f"{ROOT}.{deleted}" in v and "does not exist" in v for v in reported), reported

    kw_path, _, keyword, function = keyworded
    signature = inspect.signature(function)
    renamed = signature.replace(
        parameters=[
            p.replace(name=f"{p.name}_renamed") if p.name == keyword else p
            for p in signature.parameters.values()
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr(function, "__signature__", renamed, raising=False)
        reported = file_violations(kw_path, kw_path.read_text(encoding="utf-8"))
    assert any(f"takes no keyword {keyword!r}" in v for v in reported), reported
