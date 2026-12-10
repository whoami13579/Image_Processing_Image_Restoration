"""Test transfer functions, reconstruction, calibration math, and metrics."""

import math

import numpy as np
import pytest

from image_restoration.algorithms import inverse_response, restore, to_uint8, wiener_response
from image_restoration.config import Parameters
from image_restoration.degradation import Degradation, degradation_response
from image_restoration.frequency_filters import low_pass_response, squared_distance
from image_restoration.metrics import mse, psnr
from scripts.estimate_degradation import log_normal_cdf, minimize_log_k


def test_turbulence_on_unshifted_bins():
    k = .0025
    h = degradation_response((512, 512), Degradation("turbulence", k))
    assert h[0, 0] == 1
    assert h[200, 300] == pytest.approx(math.exp(-k * (200**2 + (-212)**2)**(5 / 6)))
    np.testing.assert_allclose(h, degradation_response((512, 512),
                               Degradation("turbulence", k * 512**(5/3), "cycles_per_pixel")))


@pytest.mark.parametrize("kind, value", [("ideal", 1), ("butterworth", .5), ("gaussian", math.exp(-.5))])
def test_filter_cutoff_and_symmetry(kind, value):
    h = low_pass_response(squared_distance((8, 16)), kind=kind, cutoff=3, order=4)
    assert h[0, 0] == 1
    assert h[0, 3] == pytest.approx(value)
    assert 0 <= h[0, 4] < value
    assert h[0, 3] == h[0, -3]


def test_inverse_and_wiener_for_complex_h_and_null_bins():
    h = np.array([0, 1e-14, .5 + .5j, 1.0j, 1])
    p = np.array([1, 1, .75, 0, 1])
    with np.errstate(all="raise"):
        inverse = inverse_response(h, p, 1e-8)
        zero_noise = wiener_response(h, 0, 1e-8)
        wiener = wiener_response(h, .1, 1e-8)
    np.testing.assert_allclose(inverse, [0, 0, .75 / h[2], 0, 1])
    np.testing.assert_allclose(zero_noise, [0, 0, 1 / h[2], -1j, 1])
    np.testing.assert_allclose(wiener, h.conj() / (np.abs(h)**2 + .1))
    ratios = np.linspace(0, 1, h.size)
    np.testing.assert_allclose(wiener_response(h, ratios, 1e-8)[1:],
                               h.conj()[1:] / (np.abs(h[1:])**2 + ratios[1:]))


@pytest.mark.parametrize("shape", [(4, 8), (1, 8), (512, 512)])
def test_identity_model_without_noise(shape):
    pixels = np.random.default_rng(77).integers(0, 256, size=shape, dtype=np.uint8)
    outputs, _, _ = restore(pixels, Parameters(low_pass="ideal", cutoff=900, wiener_k=0),
                            Degradation("identity"))
    for restored in outputs.values():
        np.testing.assert_array_equal(restored, pixels)


def test_known_periodic_sinusoid_degradation_requires_no_original():
    x = np.arange(16)
    carrier = np.cos(2 * np.pi * 3 * x / 16)
    original = np.tile(to_uint8(128 + 50 * carrier), (8, 1))
    k = .08
    attenuated = np.tile(128 + 50 * carrier * math.exp(-k * 3**(5/3)), (8, 1))
    outputs, _, _ = restore(attenuated, Parameters(low_pass="ideal", cutoff=3, wiener_k=0),
                            Degradation("turbulence", k))
    for image in outputs.values():
        np.testing.assert_array_equal(image, original)


def test_metrics_clipping_and_rounding():
    np.testing.assert_array_equal(to_uint8([-100, 0.49, .5, 1.5, 254.5, 700]), [0, 0, 1, 2, 255, 255])
    assert mse([0, 255], [255, 255]) == 255**2 / 2
    assert psnr(255**2 / 2) == pytest.approx(10 * math.log10(2))
    assert math.isinf(psnr(0))
    with pytest.raises(ValueError, match="same shape"):
        mse([0], [0, 0])


def test_fit_optimizer_and_probability_tails():
    assert minimize_log_k(lambda k: (math.log(k / .0025)) ** 2) == pytest.approx(.0025, rel=1e-7)
    scores = log_normal_cdf(np.array([-40.0, -12.0, 0.0, 8.0]))
    assert np.all(np.isfinite(scores))
    assert np.all(np.diff(scores) > 0)
    assert scores[2] == pytest.approx(-math.log(2))
