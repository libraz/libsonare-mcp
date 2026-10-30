RYE ?= rye
PY_PATHS := src tests scripts

.PHONY: format format-check lint test docs docs-check

## Rewrite every Python file into canonical form and apply safe lint fixes.
format:
	$(RYE) run ruff format $(PY_PATHS)
	$(RYE) run ruff check --fix $(PY_PATHS)

## Check-only counterpart of `format`; fails on any file `format` would change.
format-check:
	$(RYE) run ruff format --check $(PY_PATHS)

## Static analysis: ruff lint rules and pyright type checking.
lint:
	$(RYE) run ruff check $(PY_PATHS)
	$(RYE) run pyright

test:
	$(RYE) run pytest

## Regenerate the tool reference pages from the tool definitions.
docs:
	$(RYE) run python scripts/gen_tool_docs.py

## Fail when the generated tool reference is out of date.
docs-check:
	$(RYE) run python scripts/gen_tool_docs.py --check
