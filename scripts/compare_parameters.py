"""Compare low-pass and Wiener parameters at native resolution against the four references."""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from image_restoration.algorithms import METHODS, prepare, restore_prepared
from image_restoration.config import Parameters, load_config
from image_restoration.figures import comparison_grid
from image_restoration.metrics import format_psnr, measure
from image_restoration.pipeline import dataset_label, file_hash, processing_source_hash, validate_inputs

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90,
           100, 115, 130, 150, 180, 220, 260, 330)
FILTERS = (("ideal", 10), ("butterworth", 2), ("butterworth", 4), ("butterworth", 8),
           ("butterworth", 10), ("butterworth", 16), ("gaussian", 10))
WIENER_K = (0.0001, 0.0002, 0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002, 0.003,
            0.004, 0.005, 0.006, 0.008, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05,
            0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)


def candidates(p, method):
    if method == "inverse":
        for kind, order in FILTERS:
            for cutoff in CUTOFFS:
                yield replace(p, low_pass=kind, order=order, cutoff=cutoff)
    else:
        for ratio in WIENER_K:
            yield replace(p, wiener_k=ratio)


def evaluate(prepared, reference, p, method):
    images, _, diagnostics = restore_prepared(prepared, p, (method,))
    metric = measure(reference, images[method])
    response = np.abs(diagnostics[method])
    return {
        "image_mse": metric["mse"], "psnr_db": metric["psnr_db"],
        "noise_gain_std": float(10 * np.sqrt(np.mean(response ** 2))),
        "peak_gain": float(np.max(response)), "parameters": asdict(p),
    }


def choose(rows, method):
    key = lambda row: row["image_mse"]
    if method == "wiener":
        per_family = {"wiener": min(rows, key=key)}
    else:
        per_family = {kind: min((row for row in rows if row["parameters"]["low_pass"] == kind), key=key)
                      for kind in ("ideal", "butterworth", "gaussian")}
    return min(per_family.values(), key=key), per_family


def label(method, row):
    p = row["parameters"]
    score = format_psnr(row["psnr_db"])
    if method == "wiener":
        return f"Wiener K={p['wiener_k']:g} | {score} dB"
    order = f", n={p['order']}" if p["low_pass"] == "butterworth" else ""
    return f"{p['low_pass'].title()} D0={p['cutoff']:g}{order} | {score} dB"


def run(inputs, output, config, *, make_sheets=True):
    if output.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("Keep trial output outside the supplied data directory.")
    pairs = validate_inputs(inputs)
    settings = load_config(config, [pair.name for pair in pairs])
    model = settings.require_model()
    if dataset_label(model) != "homework":
        raise ValueError("The homework parameter sweep requires a sourced assignment model.")
    output.mkdir(parents=True, exist_ok=True)
    rankings, rows, files = {}, [], {}
    for pair in pairs:
        prepared = prepare(pair.degraded.pixels, settings.model_for(pair.name))
        p = settings.parameters[pair.name]
        rankings[pair.name] = {"input_hashes": pair.hashes}
        for method in METHODS:
            trials = [evaluate(prepared, pair.original.pixels, choice, method)
                      for choice in candidates(p, method)]
            best, by_family = choose(trials, method)
            selected = evaluate(prepared, pair.original.pixels, p, method)
            rankings[pair.name][method] = {"best": best, "families": by_family, "selected": selected}
            rows.extend({"image": pair.name, "method": method, **row} for row in trials)
            if not make_sheets:
                continue
            if method == "inverse":
                examples = [by_family["ideal"], by_family["butterworth"], by_family["gaussian"],
                            evaluate(prepared, pair.original.pixels,
                                     replace(Parameters(**best["parameters"]), cutoff=25), method),
                            evaluate(prepared, pair.original.pixels,
                                     replace(Parameters(**best["parameters"]), cutoff=115), method)]
            else:
                examples = [trials[i] for i in (0, 5, 12, 18, 23)] + [best]
            panels = [("Original Image", pair.original.pixels), ("Degraded Image", pair.degraded.pixels)]
            for example in examples:
                pixels, _, _ = restore_prepared(prepared, Parameters(**example["parameters"]), (method,))
                panels.append((label(method, example), pixels[method]))
            pixels, _, _ = restore_prepared(prepared, p, (method,))
            panels.append(("Selected: " + label(method, selected), pixels[method]))
            target = output / f"{Path(pair.name).stem}_{method}_trials.png"
            comparison_grid(panels, 3).save(target)
            files[target.name] = file_hash(target)
    csv_path = output / "trials.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ("image", "method", "image_mse", "psnr_db", "noise_gain_std", "peak_gain",
                  "low_pass", "cutoff", "order", "wiener_k", "min_h")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: v for k, v in row.items() if k != "parameters"}, **row["parameters"]})
    files[csv_path.name] = file_hash(csv_path)
    manifest = {"config_sha256": file_hash(config), "sweep_source_sha256": file_hash(Path(__file__)),
                "processing_sha256": processing_source_hash(ROOT / "src/image_restoration"),
                "counts": {"inverse": len(CUTOFFS) * len(FILTERS), "wiener": len(WIENER_K)},
                "images": rankings, "files": files}
    (output / "trials.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, record in rankings.items():
        print(f"{name}: {label('inverse', record['inverse']['best'])} | {label('wiener', record['wiener']['best'])}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "HW3_test_image")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/parameter_trials")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selected.json")
    parser.add_argument("--scores-only", action="store_true", help="skip PNG sheets during parameter selection")
    args = parser.parse_args()
    try:
        run(args.input, args.output, args.config, make_sheets=not args.scores_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Sweep failed: {error}\n")


if __name__ == "__main__":
    main()
