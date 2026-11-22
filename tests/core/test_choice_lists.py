"""A list of choices names each choice at most once, in every tool that takes one."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from libsonare_mcp.tools import analysis, diagnose, features, loudness, theory

CASES = [
    (analysis.AnalyzeArgs, {"path": "a.wav"}, "aspects", "key"),
    (features.FeaturesArgs, {"path": "a.wav"}, "features", "mfcc"),
    (loudness.LoudnessArgs, {"path": "a.wav"}, "platforms", "spotify"),
    (diagnose.DiagnoseArgs, {"path": "a.wav"}, "checks", "monoCompat"),
    (theory.AnalyzeArgs, {"source": "a.mid"}, "aspects", "key"),
]


@pytest.mark.parametrize(("model", "base", "field", "choice"), CASES, ids=lambda v: str(v))
def test_a_repeated_choice_is_refused(model: Any, base: dict, field: str, choice: str) -> None:
    model.model_validate({**base, field: [choice]})
    with pytest.raises(ValidationError, match=f"{field} must not repeat"):
        model.model_validate({**base, field: [choice, choice]})
