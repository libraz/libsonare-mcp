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


def test_grid_floor_is_db_range_below_the_reference() -> None:
    got = metering.grid_db(np.array([[4.0, 0.0], [1.0, 2.0]]), power=True, top_db=30.0, ref=4.0)
    assert got.max() == pytest.approx(0.0)
    assert got.min() == pytest.approx(-30.0)
