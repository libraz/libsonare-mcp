"""Case selection for the per-file parametrized checks through the ``--only`` option."""

from __future__ import annotations

import pytest


def select_ids(config: pytest.Config, all_ids: list[str]) -> list[str]:
    """The case ids to run: ``all_ids`` without ``--only``, else exactly the listed ids.

    An id ``all_ids`` does not know, or a selection that leaves nothing, is a usage error
    so that a mistyped id cannot pass as an empty green run.
    """
    only = config.getoption("only", default=None)
    if only is None:
        return list(all_ids)
    wanted = [part.strip() for part in str(only).split(",") if part.strip()]
    unknown = [i for i in wanted if i not in all_ids]
    if unknown:
        raise pytest.UsageError(f"--only: unknown id(s) {unknown}; known ids: {sorted(all_ids)}")
    if not wanted:
        raise pytest.UsageError("--only selected no case; list at least one id")
    return [i for i in all_ids if i in wanted]
