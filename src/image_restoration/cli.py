"""Module CLI and launch-mode selection shared with the desktop entry point."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

from .algorithms import METHODS, restore
from .config import load_config
from .pipeline import IMAGE_NAMES, read_input, run, validate_dataset
from .resources import CONFIG_FILE, FROZEN, INPUT_FOLDER, PROJECT, resource_path


def main(argv=None, *, desktop_default=False) -> int:
    parser = argparse.ArgumentParser(description="Restore four grayscale BMP pairs with manual inverse and Wiener filtering.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="open the viewer")
    mode.add_argument("--cli", action="store_true", help="process and save results")
    parser.add_argument("--input", type=Path, help=f"input directory (default: {INPUT_FOLDER})")
    parser.add_argument("--output", type=Path, help="output directory (default: outputs)")
    parser.add_argument("--method", action="append", choices=METHODS,
                        help="run a specific method; repeat to select both (default: both)")
    parser.add_argument("--config", type=Path, help="JSON settings (default: configs/selected.json)")
    parser.add_argument("--validate-only", action="store_true", help="verify official BMPs and report baseline metrics")
    parser.add_argument("--synthetic", action="store_true", help="process only synthetic-*.bmp test pairs")
    parser.add_argument("--provisional", action="store_true", help="allow an unverified model for a separate review run")
    parser.add_argument("--degraded", type=Path, help="restore one degraded BMP without an original or evaluation")
    parser.add_argument("--pair", choices=IMAGE_NAMES, help="settings key for --degraded when using the HW3 config")
    parser.add_argument("--summary", type=Path, help="write runtime or validation summary to a new JSON file")
    args = parser.parse_args(argv)
    arguments = sys.argv[1:] if argv is None else argv
    gui = args.gui or (desktop_default and not arguments)
    if gui and (args.method or args.synthetic or args.summary or args.provisional or args.validate_only or args.degraded):
        parser.error("The requested option applies to CLI mode.")
    if args.pair and not args.degraded:
        parser.error("--pair requires --degraded.")
    if args.validate_only and (args.degraded or args.synthetic):
        parser.error("--validate-only checks the official four-pair dataset.")
    inputs = args.input or resource_path(INPUT_FOLDER)
    config = args.config or resource_path(CONFIG_FILE)
    if gui:
        from .gui import launch
        return launch(inputs, args.output or resource_path("outputs"), config)
    try:
        if args.summary and args.summary.exists():
            raise ValueError(f"Summary destination already exists: {args.summary}")
        output = args.output or (PROJECT / "outputs" if FROZEN else Path("outputs"))
        methods = args.method or METHODS
        if args.validate_only:
            summary = validate_dataset(inputs)
            print(json.dumps(summary, indent=2))
        elif args.degraded:
            summary = restore_one(args.degraded, output, config, args.pair, methods)
        else:
            if args.output is None and (args.synthetic or args.provisional or args.method):
                raise ValueError("Supply a separate --output directory for subset or review processing.")
            result = run(inputs, output, config, methods=methods, synthetic=args.synthetic,
                         allow_provisional=args.provisional)
            summary = {"dataset": result["dataset"], "image_count": len(result["images"]),
                       "methods": result["methods"], "processing_seconds": result["processing_seconds"],
                       "output": str(output.resolve())}
            print(f"Processed {summary['image_count']} {summary['dataset']} pairs "
                  f"in {summary['processing_seconds']:.2f} s. Results: {output}")
        if args.summary:
            with args.summary.open("x", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2)
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def restore_one(degraded, output, config, pair, methods):
    from .pipeline import degraded_name

    if output.name.lower() == "outputs":
        raise ValueError("Supply a separate --output directory for a single-image run.")
    settings = load_config(config, IMAGE_NAMES)
    key = pair or next((name for name in IMAGE_NAMES if degraded_name(name) == degraded.name), None)
    if key is None:
        raise ValueError("Specify which configured pair supplies the filter settings using --pair.")
    image = read_input(degraded, expected_size=None)
    restored, timings, _ = restore(image.pixels, settings.parameters[key], settings.model_for(key), methods)
    output.mkdir(parents=True, exist_ok=True)
    for method, pixels in restored.items():
        target = output / f"{degraded.stem}_{method}.png"
        with target.open("xb") as stream:
            Image.fromarray(pixels).save(stream, format="PNG")
    print(f"Restored {degraded.name}: {output}")
    return {"methods": list(restored), "reference_pixels_used": False, "runtime_ms": timings}
