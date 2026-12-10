"""Typed restoration parameters and HW2-style JSON overrides."""

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

from .degradation import Degradation
from .frequency_filters import LOW_PASS_TYPES


@dataclass(frozen=True)
class Parameters:
    low_pass: str = "butterworth"
    cutoff: float = 40.0
    order: int = 10
    wiener_k: float = 0.005
    min_h: float = 1e-8

    def __post_init__(self):
        if self.low_pass not in LOW_PASS_TYPES:
            raise ValueError("low_pass must be ideal, butterworth, or gaussian.")
        if type(self.order) is not int or not 1 <= self.order <= 32:
            raise ValueError("Butterworth order must be an integer from 1 to 32.")
        for name, lower, upper in (("cutoff", 1e-6, 1e6), ("wiener_k", 0, 1e6),
                                   ("min_h", 1e-15, 1)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number from {lower:g} to {upper:g}.")


@dataclass(frozen=True)
class Settings:
    degradation: Degradation | None
    parameters: dict[str, Parameters]
    degradation_overrides: dict[str, float]

    def require_model(self) -> Degradation:
        if self.degradation is None:
            raise ValueError("Missing official degradation formula/parameter in the configuration. "
                             "Use --validate-only to check the image pairs.")
        return self.degradation

    def model_for(self, name: str) -> Degradation:
        model = self.require_model()
        if name in self.degradation_overrides:
            return replace(model, parameter=self.degradation_overrides[name])
        return model


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key.")
    return result


def parse_config(content: bytes, names) -> Settings:
    config = json.loads(content.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(config, dict) or set(config) - {"degradation", "degradation_overrides", "defaults", "images"}:
        raise ValueError("Use degradation, degradation_overrides, defaults, and images objects.")
    defaults = Parameters(**config.get("defaults", {}))
    names = tuple(names)
    overrides = config.get("images", {})
    if not isinstance(overrides, dict) or set(overrides) - set(names):
        raise ValueError("Image overrides must use validated original BMP filenames.")
    model = config.get("degradation")
    model = None if model is None else Degradation(**model)
    system_overrides = config.get("degradation_overrides", {})
    if (not isinstance(system_overrides, dict) or set(system_overrides) - set(names)
            or (system_overrides and model is None)):
        raise ValueError("System parameter overrides require a model and validated original BMP filenames.")
    for value in system_overrides.values():
        replace(model, parameter=value)
    return Settings(model, {name: replace(defaults, **overrides.get(name, {})) for name in names},
                    system_overrides)


def load_config(path: Path, names) -> Settings:
    try:
        return parse_config(path.read_bytes(), names)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid configuration {path}: {error}") from error
