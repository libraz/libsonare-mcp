"""Spectral grids the server scales itself read like the library's own dB views."""

from __future__ import annotations

import libsonare
import numpy as np
import pytest

from libsonare_mcp.core import metering, render

SR = 22050


def _noise() -> np.ndarray:
    rng = np.random.default_rng(7)
    return (0.1 * rng.standard_normal(SR)).astype(np.float32)


def test_magnitude_grid_matches_the_stft_view() -> None:
    res = libsonare.stft(_noise(), SR, 1024, 256, db=True)
    mag = np.asarray(res.magnitude, dtype=np.float32)
    got = metering.grid_db(mag, power=False, top_db=render.DB_RANGE)
    assert got.shape == mag.shape
    np.testing.assert_allclose(got, np.asarray(res.db), atol=1e-3)


def test_power_grid_matches_the_mel_view() -> None:
    res = libsonare.mel_spectrogram(_noise(), SR, 1024, 256, 64)
    power = np.asarray(res.power, dtype=np.float32)
    got = metering.grid_db(power, power=True, top_db=render.DB_RANGE)
    np.testing.assert_allclose(got, np.asarray(res.db), atol=1e-3)


@pytest.mark.parametrize("channel_count", [1, 2, 3])
def test_crest_factor_is_absent_for_silence(channel_count: int) -> None:
    channels = np.zeros((channel_count, 4096), dtype=np.float32)
    assert metering.crest_db(channels, 48000) is None


def test_rms_retains_very_quiet_nonzero_channels() -> None:
    channels = np.zeros((2, 4096), dtype=np.float32)
    channels[0] = 1e-25
    assert metering.rms_db(channels, SR) == pytest.approx(-503.0103, abs=1e-3)


def test_grid_floor_is_db_range_below_the_reference() -> None:
    reference, depth = 4.0, 30.0
    got = metering.grid_db(
        np.array([[reference, 0.0], [1.0, 2.0]]), power=True, top_db=depth, ref=reference
    )
    # A fused subtraction can retain the rounding error in the float32 reference level.
    reference_db = np.float32(10 * np.log10(reference))
    reference_ulp = float(np.spacing(reference_db))
    assert got.max() == pytest.approx(0.0, abs=reference_ulp)
    assert got.min() == pytest.approx(
        -depth, abs=reference_ulp + float(np.spacing(np.float32(depth)))
    )
