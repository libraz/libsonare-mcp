"""audio_diagnose reports its clipping sample ratios at one precision."""

from __future__ import annotations

from types import SimpleNamespace

from libsonare_mcp.tools import diagnose


def test_clip_ratios_share_one_precision() -> None:
    n = 100_000
    clip = SimpleNamespace(
        clipped_samples=3,
        run_count=1,
        flat_run_count=1,
        longest_flat_run_samples=3,
        flat_sample_count=3,
        flat_level=0.5,
    )
    regions = SimpleNamespace(regions=[], clipping_ratio=3 / n)
    metrics = diagnose._clip_metrics(clip, n, regions)
    assert metrics["clipped_ratio"] == 3e-5
    assert metrics["flat_top_ratio"] == metrics["clipped_ratio"]
