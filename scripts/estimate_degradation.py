"""Estimate the assigned turbulence parameter with a clipped Gaussian likelihood."""

import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from image_restoration.fourier import fft2, ifft2
from image_restoration.frequency_filters import squared_distance
from image_restoration.pipeline import file_hash, validate_inputs

ROOT = Path(__file__).resolve().parents[1]
SIGMA = 10.0
# The Chapter 5 examples motivate the order of magnitude, but the fit searches
# a much wider positive range and does not take any example as the answer.
K_BOUNDS = (1e-7, 0.05)
# Three-point Gauss-Legendre integration of the continuous Gaussian density
# across the one-gray-level quantization cell, normalized to its center density.
NODE = math.sqrt(3 / 5) / 2
WEIGHT = np.array([5 / 18, 4 / 9, 5 / 18])


def log_normal_cdf(z):
    tails = z < -30
    result = np.empty_like(z)
    probability = np.fromiter((0.5 * math.erfc(-x / math.sqrt(2)) for x in z[~tails]),
                              dtype=np.float64, count=np.count_nonzero(~tails))
    result[~tails] = np.log(probability)
    x = -z[tails]
    inverse2 = 1 / (x * x)
    result[tails] = (-x * x / 2 - np.log(x) - math.log(2 * math.pi) / 2
                     + np.log1p(-inverse2 + 3 * inverse2 ** 2 - 15 * inverse2 ** 3))
    return result


class FitPair:
    def __init__(self, pair, quantization="round"):
        self.pair = pair
        self.source = fft2(pair.original.pixels.astype(np.float64))
        self.radial_power = squared_distance(self.source.shape) ** (5.0 / 6.0)
        self.observed = pair.degraded.pixels.astype(np.float64)
        self.dark = self.observed == 0
        self.bright = self.observed == 255
        self.interior = ~(self.dark | self.bright)
        self.offset = 0.5 if quantization == "floor" else 0.0

    def predict(self, k):
        return ifft2(self.source * np.exp(-k * self.radial_power)).real

    def score(self, k):
        predicted = self.predict(k)
        z = (self.observed[self.interior] + self.offset - predicted[self.interior]) / SIGMA
        # Density at each quadrature node divided by density at the cell center.
        dz = NODE / SIGMA
        delta = z * dz
        integration = (WEIGHT[0] * np.exp(delta - dz * dz / 2) + WEIGHT[1]
                       + WEIGHT[2] * np.exp(-delta - dz * dz / 2))
        interior = (-z * z / 2 - math.log(SIGMA * math.sqrt(2 * math.pi)) + np.log(integration))
        dark = log_normal_cdf((0.5 + self.offset - predicted[self.dark]) / SIGMA)
        bright = log_normal_cdf((predicted[self.bright] - (254.5 + self.offset)) / SIGMA)
        return -float(interior.sum() + dark.sum() + bright.sum())

    def diagnostics(self, k):
        predicted = self.predict(k)
        residual = self.observed - predicted
        safe = (predicted >= 35) & (predicted <= 220)
        rounded_prediction = np.floor(np.clip(predicted, 0, 255) + (0.5 - self.offset))
        return {
            "negative_log_likelihood": self.score(k),
            "noiseless_prediction_mse": float(np.mean((self.observed - rounded_prediction) ** 2)),
            "interior_residual_mean": float(np.mean(residual[safe])),
            "interior_residual_std": float(np.std(residual[safe])),
            "interior_sample_count": int(np.count_nonzero(safe)),
            "observed_saturation_pct": 100 * float(np.mean(~self.interior)),
        }


def minimize_log_k(objective, bounds=K_BOUNDS):
    """Coarse log-grid search followed by golden-section refinement."""
    grid = np.linspace(*map(math.log, bounds), 17)
    scores = [objective(math.exp(x)) for x in grid]
    best = int(np.argmin(scores))
    if best in (0, len(grid) - 1):
        raise ValueError("The estimated parameter is on the search boundary. Extend the search bounds.")
    lo, hi = grid[best - 1], grid[best + 1]
    ratio = (math.sqrt(5) - 1) / 2
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    score_left, score_right = objective(math.exp(left)), objective(math.exp(right))
    while hi - lo > 1e-8:
        if score_left < score_right:
            hi, right, score_right = right, left, score_left
            left = hi - ratio * (hi - lo)
            score_left = objective(math.exp(left))
        else:
            lo, left, score_left = left, right, score_right
            right = lo + ratio * (hi - lo)
            score_right = objective(math.exp(right))
    return math.exp((lo + hi) / 2)


def estimate(pairs, quantization):
    estimators = [FitPair(pair, quantization) for pair in pairs]
    pooled = minimize_log_k(lambda k: sum(fit.score(k) for fit in estimators))
    summaries = {}
    for fit in estimators:
        k = minimize_log_k(fit.score)
        summaries[fit.pair.name] = {
            "input_hashes": fit.pair.hashes, "k": k, "pooled": fit.diagnostics(pooled),
            "separate": fit.diagnostics(k),
        }
    lr = max(0, 2 * sum(row["pooled"]["negative_log_likelihood"]
                        - row["separate"]["negative_log_likelihood"] for row in summaries.values()))
    # Tail probability for chi-square(3), under the independent-pixel model.
    p = math.erfc(math.sqrt(lr / 2)) + math.sqrt(2 * lr / math.pi) * math.exp(-lr / 2)
    return {"units": "bins", "sigma": SIGMA, "quantization": quantization, "bounds": K_BOUNDS,
            "pooled_k": pooled, "likelihood_ratio": lr, "nominal_chi_square_p": p,
            "images": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "HW3_test_image")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/model_fit.json")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("Keep model-fit output outside the supplied data directory.")
    pairs = validate_inputs(args.input)
    data = {"fit_source_sha256": file_hash(Path(__file__)),
            **estimate(pairs, "round"), "floor_sensitivity": estimate(pairs, "floor")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        stage = Path(stream.name)
        stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    stage.replace(args.output)
    print(f"Pooled k = {data['pooled_k']:.10g} bins^(-5/3), likelihood ratio = {data['likelihood_ratio']:.4f}")
    for name, record in data["images"].items():
        print(f"{name}: k = {record['k']:.10g}, interior residual SD = {record['separate']['interior_residual_std']:.4f}")


if __name__ == "__main__":
    main()
