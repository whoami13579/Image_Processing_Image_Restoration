"""Degradation models on the unshifted frequency grid.

An exercise example or a model estimated from BMPs is not assignment evidence.
The homework configuration supplies the assignment's formula and its provenance.
"""

from dataclasses import dataclass
import math

import numpy as np

from .frequency_filters import squared_distance


@dataclass(frozen=True)
class Degradation:
    model: str
    parameter: float | None = None
    units: str = "bins"
    source: str = ""
    verified: bool = False

    def __post_init__(self):
        if self.model not in ("identity", "turbulence", "gaussian"):
            raise ValueError("Unknown degradation model.")
        if self.units not in ("bins", "cycles_per_pixel"):
            raise ValueError("Unknown degradation frequency units.")
        if self.model == "identity":
            if self.parameter is not None:
                raise ValueError("Identity degradation takes no system parameter.")
        elif (type(self.parameter) not in (int, float) or not 0 < self.parameter <= 1e6
              or not math.isfinite(self.parameter)):
            raise ValueError("The degradation system parameter must be positive and finite.")
        if not isinstance(self.source, str) or type(self.verified) is not bool:
            raise ValueError("Degradation provenance requires a source and a boolean verified flag.")
        if self.verified and (not self.source.strip() or self.model == "identity"):
            raise ValueError("Verified degradation requires assignment provenance and a non-test model.")


def degradation_response(shape, model: Degradation) -> np.ndarray:
    if model.model == "identity":
        return np.ones(shape, dtype=np.float64)
    distance2 = squared_distance(shape, units=model.units)
    with np.errstate(under="ignore"):
        if model.model == "turbulence":
            return np.exp(-model.parameter * distance2 ** (5.0 / 6.0))
        return np.exp(-model.parameter * distance2)
