"""Full-frame comparisons on the same 8-bit intensity scale as the saved images."""

import math

import numpy as np


def mse(reference, image) -> float:
    expected = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(image, dtype=np.float64)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError("MSE requires nonempty images of the same shape.")
    return float(np.mean((expected - actual) ** 2))


def psnr(error: float) -> float:
    return math.inf if error == 0 else 10.0 * math.log10(255.0 ** 2 / error)


def measure(reference, image) -> dict:
    error = mse(reference, image)
    pixels = np.asarray(image, dtype=np.float64)
    # The JSON manifest uses null for an infinite PSNR (a perfect match).
    return {
        "mse": error, "psnr_db": psnr(error) if error else None,
        "mean": float(pixels.mean()), "std": float(pixels.std()),
        "saturated_pct": 100 * np.count_nonzero((pixels == 0) | (pixels == 255)) / pixels.size,
    }


def format_psnr(value) -> str:
    return "inf" if value is None else f"{value:.2f}"
