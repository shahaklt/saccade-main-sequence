import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mainseq import fit, model


def test_too_few_points_returns_none():
    assert fit([1, 2, 3], [10, 20, 30]) is None


def test_recovers_known_params():
    rng = np.random.default_rng(0)
    amps = np.linspace(1, 40, 60)
    vpeaks = model(amps, 600.0, 12.0) + rng.normal(0, 5, amps.shape)
    f = fit(amps, vpeaks)
    assert f is not None
    assert abs(f["vmax"] - 600.0) < 60.0
    assert abs(f["c"] - 12.0) < 4.0


def test_curve_is_monotonic_increasing():
    amps = np.linspace(1, 40, 50)
    vpeaks = model(amps, 500.0, 10.0)
    f = fit(amps, vpeaks)
    assert np.all(np.diff(f["ys"]) >= -1e-6)


def test_curve_saturates_below_vmax():
    amps = np.linspace(1, 40, 50)
    vpeaks = model(amps, 500.0, 10.0)
    f = fit(amps, vpeaks)
    assert f["ys"].max() < f["vmax"] + 1e-6
