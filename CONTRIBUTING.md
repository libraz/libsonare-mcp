# Contributing to libsonare-mcp

Contributions are welcome, including small and unfinished ones: a rough patch, a test case that fails, or just an issue describing what went wrong. A maintainer reviews every pull request, finishes what is missing, and merges it, so you do not need to get everything in this document right, or even read all of it.

## What a pull request needs

- A description of what the change does and why. If the intent is clear, the maintainer can verify the behaviour.
- If you can, a run of the tests for the part you changed.

That is all. A red check, a missing translation, a test you did not write or a tool reference you did not regenerate is fine: say what you know in the pull request, and the maintainer will finish it or tell you what is left. Target `main`.

For a larger change, such as a new tool or a new argument shape, opening an issue first to describe the idea can save you work. It is not required.

Reporting a bug you do not intend to fix is a useful contribution too, and needs none of the setup below.

### What the maintainer can verify

The maintainer tests on macOS. If your change or bug depends on Linux (the audio player `audio_play` picks, an `ffmpeg` build, a file system), describe what you see there, because it may not be reproducible on the maintainer's side.

## What you are contributing to

An MCP server in Python over two engines the same maintainer owns:

- `src/libsonare_mcp/tools/` holds one module per tool family; each defines its tools' input models and handlers.
- `src/libsonare_mcp/core/` holds what the tools share: paths and atomic writes, audio input and output, the project file, the catalog, errors and the input schema.
- `scripts/gen_tool_docs.py` writes the tool reference under `docs/en/tools/` from the tool definitions.

Audio analysis, DSP, rendering and decoding belong to [libsonare](https://github.com/libraz/libsonare); music theory and generation belong to [libcantus](https://github.com/libraz/libcantus). A wrong tempo, key, loudness or chord that the engine itself returns is an issue for that repository.

The rest of this document has two parts. [Checklist](#checklist) describes what a finished change looks like. [Reference](#reference) explains how the checks behave.

## Development setup

Python 3.11 or later (`.python-version` pins the development interpreter) and [uv](https://docs.astral.sh/uv/). Use uv; the Makefile runs every tool through it.

```sh
uv sync               # the server, libsonare and libcantus from PyPI, and the dev tools
make format           # ruff format and safe lint fixes
make lint             # ruff check and pyright
make test             # pytest
make docs             # regenerate the tool reference
make ci               # format-check, lint, test and docs-check
uv run pytest tests/tools/test_analysis.py    # one file
```

## What CI requires

| Workflow | Job | Runs on | Checks |
| --- | --- | --- | --- |
| `.github/workflows/ci.yml` | `Python 3.11`, `Python 3.14` | push to `main`, every pull request | ruff format check, ruff lint, pyright, pytest, tool reference check |

The jobs run the same checks as `make ci`. A red check is not a reason to hold a pull request back.

## Checklist

This is what a change looks like by the time it is merged. The maintainer checks it and fills in what is missing, so none of it is needed for a first pull request.

- Keep `tools/*` modules importing `core/*` only, never each other.
- Derive tool input models from `core.schema.StrictModel` and give every parameter a `description`.
- Raise `core.errors.ToolError` for a tool failure, worded as "<tool>: <what is wrong>. <how to fix>".
- List a new tool in `server.TOOL_ORDER` and regenerate the reference with `make docs`.
- Map a public libsonare name the change starts or stops using in `tests/libsonare_coverage.json`.
- Generate test inputs in `tests/fixtures.py` rather than committing audio files.
- Add a test that fails without the fix when a change fixes a defect.
- Change a guide page in `docs/en/` and `docs/ja/` together. English text in the Japanese tree is fine; the maintainer translates it.

### Commit messages

Conventional Commits, in English: `type(scope): summary`, lowercase after the colon, no trailing period. A body, when there is one, is a blank line followed by `- ` bullets. Commit messages can be rewritten at merge, so do not let them hold up a pull request.

## Reference

Nothing in this section asks anything of you; read it when a checklist item or a check puzzles you.

- The conformance tests list every tool and check that each parameter has a description and each tool a budget probe, so a new tool without them fails `make test`.
- `make docs-check` fails when a tool definition changed and `docs/en/tools/` was not regenerated.
- Tests marked `needs_core` are strict expected failures: they describe a libsonare entry or behaviour the installed engine does not provide yet, and they turn red as an unexpected pass once it does. The commit that adopts the entry deletes the marker.
- Async tests need `pytestmark = pytest.mark.anyio`.
- `--only a,b` narrows the per-module contract and naming tests to those case ids.

## Reporting issues

Search the existing issues first, then include the tool call (tool name and arguments), what happened, what you expected, the libsonare-mcp, libsonare and libcantus versions (`music_capabilities` reports them), the MCP client, and your OS and its display language. For a problem with a particular file, the file matters more than anything else in the report.

Security vulnerabilities go through the process in [SECURITY.md](SECURITY.md), not the public issue tracker.

## Licence

By contributing, you agree that your contributions are licensed under the MIT License.
