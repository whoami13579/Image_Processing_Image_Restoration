"""Restore grayscale intensities using an explicit FFT and transfer functions."""

from time import perf_counter

import numpy as np

from .config import Parameters
from .degradation import Degradation, degradation_response
from .fourier import fft2, ifft2
from .frequency_filters import low_pass_response, squared_distance

LABELS = {
    "original": "Original Image",
    "degraded": "Degraded Image",
    "inverse": "Direct Inverse Filtering + LPF",
    "wiener": "Wiener Filtering",
}
METHODS = ("inverse", "wiener")


def to_uint8(values) -> np.ndarray:
    """Clip to the original intensity scale and round half up."""
    if not np.all(np.isfinite(values)):
        raise ValueError("Restoration produced non-finite intensities.")
    return np.floor(np.clip(values, 0.0, 255.0) + 0.5).astype(np.uint8)


def inverse_response(h, low_pass, min_h):
    """Form P/H only on accepted, numerically invertible bins."""
    h = np.asarray(h, dtype=np.complex128)
    response = np.zeros(h.shape, dtype=np.complex128)
    accepted = (low_pass > 0) & (np.abs(h) >= min_h)
    np.divide(low_pass, h, out=response, where=accepted)
    return response


def wiener_response(h, noise_to_signal, min_h):
    """Form H* / (|H|² + Sn/Sf), with a floor for a vanishing denominator."""
    h = np.asarray(h, dtype=np.complex128)
    ratio = np.asarray(noise_to_signal, dtype=np.float64)
    if np.any(~np.isfinite(ratio)) or np.any(ratio < 0):
        raise ValueError("Wiener noise-to-signal power ratio must be finite and nonnegative.")
    denominator = np.abs(h) ** 2 + ratio
    response = np.zeros(h.shape, dtype=np.complex128)
    np.divide(h.conj(), denominator, out=response, where=denominator >= min_h ** 2)
    return response


def prepare(image, model: Degradation):
    """Compute shared G, H, and radial distance in DFT bins."""
    pixels = np.asarray(image, dtype=np.float64)
    if pixels.ndim != 2 or not pixels.size or not np.all(np.isfinite(pixels)):
        raise ValueError("Expected a finite two-dimensional grayscale image.")
    return fft2(pixels), degradation_response(pixels.shape, model), squared_distance(pixels.shape)


def apply_response(spectrum, response):
    spatial = ifft2(spectrum * response)
    real_scale = max(1.0, np.max(np.abs(spatial.real)))
    if np.max(np.abs(spatial.imag)) > 1e-10 * real_scale:
        raise ValueError("The response does not preserve the symmetry of a real image spectrum.")
    return to_uint8(spatial.real)


def restore_prepared(prepared, p: Parameters, methods=METHODS):
    spectrum, h, distance2 = prepared
    methods = tuple(methods)
    if not methods or set(methods) - set(METHODS) or len(set(methods)) != len(methods):
        raise ValueError("Choose distinct restoration methods.")
    pixels, timings = {}, {}
    diagnostics = {"spectrum": spectrum, "degradation": h}
    for method in methods:
        start = perf_counter()
        if method == "inverse":
            low_pass = low_pass_response(distance2, kind=p.low_pass, cutoff=p.cutoff, order=p.order)
            diagnostics["low_pass"] = low_pass
            response = inverse_response(h, low_pass, p.min_h)
        else:
            response = wiener_response(h, p.wiener_k, p.min_h)
        diagnostics[method] = response
        pixels[method] = apply_response(spectrum, response)
        timings[method] = 1000 * (perf_counter() - start)
    return pixels, timings, diagnostics


def restore(image, parameters: Parameters, model: Degradation, methods=METHODS):
    """Restore using only degraded pixels, H, and the supplied filter settings."""
    start = perf_counter()
    prepared = prepare(image, model)
    shared_ms = 1000 * (perf_counter() - start)
    pixels, timings, diagnostics = restore_prepared(prepared, parameters, methods)
    return pixels, {"shared_fft_model": shared_ms, **timings}, diagnostics
