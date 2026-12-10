"""Check forward and inverse transforms independently against direct DFT sums."""

from dataclasses import replace
import cmath
import math

import numpy as np
import pytest

from image_restoration.fourier import center_spectrum, fft1, fft2, ifft1, ifft2, signed_frequencies


def direct_1d(x, inverse=False):
    n = len(x)
    sign = 1 if inverse else -1
    return [sum(value * cmath.exp(sign * 2j * math.pi * k * t / n)
                for t, value in enumerate(x)) / (n if inverse else 1) for k in range(n)]


def direct_2d(image, inverse=False):
    h, w = image.shape
    sign = 1 if inverse else -1
    out = np.zeros_like(image, dtype=complex)
    for v, u in np.ndindex(image.shape):
        out[v, u] = sum(image[y, x] * cmath.exp(sign * 2j * math.pi * (y*v/h + x*u/w))
                        for y, x in np.ndindex(image.shape)) / (h * w if inverse else 1)
    return out


@pytest.mark.parametrize("length", [1, 2, 4, 8, 16])
def test_batch_fft_and_inverse_match_direct_dft(length):
    data = np.random.default_rng(length).normal(size=(3, length)) + 1j * np.arange(length)
    np.testing.assert_allclose(fft1(data), [direct_1d(row) for row in data], atol=1e-11)
    np.testing.assert_allclose(ifft1(data), [direct_1d(row, True) for row in data], atol=1e-11)
    np.testing.assert_allclose(ifft1(fft1(data)), data, atol=1e-11)


@pytest.mark.parametrize("shape", [(1, 1), (2, 4), (4, 8), (1, 8), (8, 1)])
def test_2d_transform_and_inverse_against_full_double_sum(shape):
    data = np.random.default_rng(42).normal(size=shape) + 1j
    np.testing.assert_allclose(fft2(data), direct_2d(data), atol=1e-11)
    np.testing.assert_allclose(ifft2(data), direct_2d(data, True), atol=1e-11)
    np.testing.assert_allclose(ifft2(fft2(data)), data, atol=1e-11)


@pytest.mark.parametrize("shape", [(0,), (6,), (4, 3)])
def test_non_power_of_two_rejected(shape):
    with pytest.raises(ValueError, match="power of two"):
        fft1(np.zeros(shape))


@pytest.mark.parametrize("shape", [(5, 7), (4, 8), (1, 1)])
def test_manual_center_index_permutation(shape):
    spectrum = np.arange(math.prod(shape)).reshape(shape)
    centered = center_spectrum(spectrum)
    h, w = shape
    assert centered[h // 2, w // 2] == spectrum[0, 0]
    for y, x in np.ndindex(shape):
        assert centered[(y + h // 2) % h, (x + w // 2) % w] == spectrum[y, x]
    dc_only = center_spectrum(fft2(np.ones((4, 8))))
    assert np.unravel_index(np.abs(dc_only).argmax(), dc_only.shape) == (2, 4)


def test_signed_frequencies_match_centered_lecture_grid():
    np.testing.assert_array_equal(signed_frequencies(4), [0, 1, -2, -1])
    np.testing.assert_array_equal(signed_frequencies(5), [0, 1, 2, -2, -1])
    np.testing.assert_array_equal(signed_frequencies(4, units="cycles_per_pixel"), [0, .25, -.5, -.25])
    np.testing.assert_array_equal(signed_frequencies(512)[[0, 255, 256, 511]], [0, 255, -256, -1])
