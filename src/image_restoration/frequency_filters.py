"""Manually sampled radial low-pass transfer functions."""

import numpy as np

from .fourier import signed_frequencies

LOW_PASS_TYPES = ("ideal", "butterworth", "gaussian")


def squared_distance(shape: tuple[int, int], *, units="bins") -> np.ndarray:
    v, u = (signed_frequencies(n, units=units) for n in shape)
    return v[:, None] ** 2 + u[None, :] ** 2


def low_pass_response(distance2, *, kind, cutoff, order=10):
    if kind not in LOW_PASS_TYPES or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Choose a known low-pass filter and a positive finite cutoff.")
    if kind == "ideal":
        return (np.sqrt(distance2) <= cutoff).astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        ratio2 = (np.sqrt(distance2) / cutoff) ** 2
        if kind == "gaussian":
            return np.exp(-0.5 * ratio2)
        if type(order) is not int or not 1 <= order <= 32:
            raise ValueError("Butterworth order must be an integer from 1 to 32.")
        return 1.0 / (1.0 + ratio2 ** order)
