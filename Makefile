RYE ?= rye
PY_PATHS := src tests scripts
## Narrow `lint` to these paths (ruff and pyright both); empty means the whole tree.
LINT_PATHS ?=
PYTEST_ARGS ?=

.PHONY: format format-check lint test docs docs-check ci

## Rewrite every Python file into canonical form and apply safe lint fixes.
format:
	$(RYE) run ruff format $(PY_PATHS)
	$(RYE) run ruff check --fix $(PY_PATHS)

## Check-only counterpart of `format`; fails on any file `format` would change.
format-check:
	$(RYE) run ruff format --check $(PY_PATHS)

## Static analysis: ruff lint rules and pyright type checking.
lint:
	$(RYE) run ruff check $(or $(LINT_PATHS),$(PY_PATHS))
	$(RYE) run pyright $(LINT_PATHS)

test:
	$(RYE) run pytest $(PYTEST_ARGS)

## Regenerate the tool reference pages from the tool definitions.
docs:
	$(RYE) run python scripts/gen_tool_docs.py

## Fail when the generated tool reference is out of date.
docs-check:
	$(RYE) run python scripts/gen_tool_docs.py --check

## Everything CI runs: formatting, lint, tests and the generated reference check.
ci: format-check lint test docs-check
