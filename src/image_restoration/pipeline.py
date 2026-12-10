"""Validate the four image pairs, restore each degraded BMP, and publish artifacts."""

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from .algorithms import LABELS, METHODS, restore
from .config import load_config
from .figures import comparison_grid, save_spectrum
from .metrics import measure

IMAGE_NAMES = tuple(f"3-{number}.bmp" for number in range(1, 5))
IMAGE_SIZE = (512, 512)
RESULTS_FILE = "results.json"
SUMMARY_FILE = "summary.csv"
ASSIGNMENT_URL = "https://ecourse2.ccu.edu.tw/mod/assign/view.php?id=1435268"

# SHA-256 digests from the eight members of the downloaded HW3_test_image.zip.
# This allows validation without redistributing the archive or its images.
OFFICIAL_HASHES = {
    "3-1.bmp": "02e4911691c89ed637e23d0ab3afca3d5a0533c78b61ec42503f6a1704880a6a",
    "3-1_degradation.bmp": "cb6d0606c865d534e03015faea1e04bba7b03eaf9442d76824a0de79ce0f087f",
    "3-2.bmp": "32e0fc74e3372e2dd4ea117c3f70b6c6d940c7b3faa31a84707721cdf66ddbc9",
    "3-2_degradation.bmp": "5db96fdb8a197f279c418409c7c1ed29b71a7490cf2b88a71b2347775f137e6d",
    "3-3.bmp": "c79868a083b051577cff7378096b2e52a6fb085786544ffae476a7338ecd1d4f",
    "3-3_degradation.bmp": "7b7a7d652a64417728978d59280196c5c2d01cf3af2adefd83e942a0c928fc28",
    "3-4.bmp": "d22b1e8d71ec7cffbbdc0e38264135a22ff570b06be060e3fad44500dfb32075",
    "3-4_degradation.bmp": "541b6f02c0facc161179a46c258b5e2fa3e6583e74dd936a81d44486e275e00e",
}


@dataclass(frozen=True)
class InputImage:
    name: str
    original_bytes: bytes
    pixels: np.ndarray

    @property
    def checksum(self):
        return sha256(self.original_bytes)


@dataclass(frozen=True)
class ImagePair:
    original: InputImage
    degraded: InputImage

    @property
    def name(self):
        return self.original.name

    @property
    def hashes(self):
        return {image.name: image.checksum for image in (self.original, self.degraded)}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def degraded_name(name: str) -> str:
    return f"{Path(name).stem}_degradation.bmp"


def read_input(path: Path, *, expected_size=IMAGE_SIZE) -> InputImage:
    try:
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as bmp:
            if bmp.format != "BMP" or (expected_size is not None and bmp.size != expected_size):
                raise ValueError(f"expected a BMP of size {expected_size or 'matching the model'}")
            if len(data) < 30 or struct.unpack_from("<H", data, 28)[0] != 8 or bmp.mode not in ("L", "P"):
                raise ValueError("expected native 8-bit grayscale BMP samples")
            if bmp.mode == "P":
                rgb = np.asarray(bmp.convert("RGB"))
                if np.any(rgb[..., :1] != rgb):
                    raise ValueError("the BMP contains non-grayscale pixels")
                pixels = rgb[..., 0].copy()
            else:
                pixels = np.array(bmp)
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid input {path}: {error}") from error
    return InputImage(path.name, data, pixels)


def read_pair(folder: Path, name: str) -> ImagePair:
    return ImagePair(read_input(folder / name), read_input(folder / degraded_name(name)))


def validate_inputs(folder: Path, *, synthetic=False) -> list[ImagePair]:
    if not folder.is_dir():
        raise ValueError(f"Input directory does not exist: {folder}")
    present = {path.name for path in folder.iterdir() if path.suffix.lower() == ".bmp"}
    names = IMAGE_NAMES
    if synthetic:
        names = tuple(sorted(n for n in present if n.startswith("synthetic-")
                             and not n.endswith("_degradation.bmp")))
    expected = {*names, *(degraded_name(name) for name in names)}
    if not names or present != expected:
        missing = ", ".join(sorted(expected - present)) or "none"
        extra = ", ".join(sorted(present - expected)) or "none"
        raise ValueError(f"Expected {'labeled synthetic' if synthetic else 'all four official'} BMP pairs. "
                         f"Missing: {missing}. Unexpected: {extra}.")
    pairs = [read_pair(folder, name) for name in names]
    if not synthetic:
        for pair in pairs:
            for name, actual in pair.hashes.items():
                if actual != OFFICIAL_HASHES[name]:
                    raise ValueError(f"{name} differs from the supplied course ZIP.")
    return pairs


def pairing_correlations(pairs) -> list[list[float | None]]:
    def normalized_blocks(pixels):
        vector = pixels.reshape(32, 16, 32, 16).mean(axis=(1, 3)).ravel()
        vector -= vector.mean()
        norm = np.sqrt(np.sum(vector ** 2))
        return vector / norm if norm else None

    originals = [normalized_blocks(pair.original.pixels) for pair in pairs]
    degraded = [normalized_blocks(pair.degraded.pixels) for pair in pairs]
    return [[float(np.sum(o * d)) if o is not None and d is not None else None
             for d in degraded] for o in originals]


def validate_dataset(folder: Path) -> dict:
    pairs = validate_inputs(folder)
    return {"pairs": {pair.name: pair.hashes for pair in pairs},
            "block_mean_correlation": pairing_correlations(pairs),
            "baseline": {pair.name: measure(pair.original.pixels, pair.degraded.pixels) for pair in pairs}}


def processing_source_hash(folder: Path) -> str:
    """Fingerprint shipped module files, which the frozen build records separately."""
    names = ("algorithms", "config", "degradation", "figures", "fourier",
             "frequency_filters", "metrics", "pipeline")
    if all((folder / f"{name}.py").is_file() for name in names):
        return sha256(b"".join(bytes.fromhex(file_hash(folder / f"{name}.py")) for name in names))
    return json.loads((folder.parent / "_build_manifest.json").read_text(encoding="utf-8"))["processing_sha256"]


@contextmanager
def output_lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".publish-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another process is publishing to {folder}.") from error
    try:
        yield
    finally:
        lock.rmdir()


def artifact_paths(name, methods=METHODS):
    stem = Path(name).stem
    return {
        "original": f"original/{name}", "degraded": f"degraded/{degraded_name(name)}",
        **{method: f"{method}/{stem}.png" for method in methods},
        "comparison": f"comparisons/{stem}_comparison.png",
        "spectrum": f"spectra/{stem}_spectrum.png",
    }


def dataset_label(model, *, synthetic=False):
    if synthetic:
        return "synthetic"
    if model.verified and ASSIGNMENT_URL in model.source:
        return "homework"
    return "provisional"


def write_summary(path, records):
    fields = ("image", "method", "mse", "psnr_db", "runtime_ms")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, record in records.items():
            for method, metric in record["metrics"].items():
                writer.writerow({"image": name, "method": method, "mse": metric["mse"],
                                 "psnr_db": "inf" if metric["psnr_db"] is None else metric["psnr_db"],
                                 "runtime_ms": record["runtime_ms"].get(method, "")})


def run(input_dir: Path, output_dir: Path, config: Path, *, methods=METHODS, synthetic=False,
        allow_provisional=False) -> dict:
    start = perf_counter()
    incoming, outgoing = input_dir.resolve(), output_dir.resolve()
    if incoming.is_relative_to(outgoing) or outgoing.is_relative_to(incoming):
        raise ValueError("Choose an output directory separate from the input directory.")
    pairs = validate_inputs(incoming, synthetic=synthetic)
    config_hash = file_hash(config)
    settings = load_config(config, [pair.name for pair in pairs])
    model = settings.require_model()
    dataset = dataset_label(model, synthetic=synthetic)
    if dataset == "provisional" and (not allow_provisional or "outputs" == outgoing.name.lower()):
        raise ValueError("Use --provisional and a separate output directory for an unverified model.")
    methods = tuple(methods)
    if outgoing.name.lower() == "outputs" and (synthetic or methods != METHODS):
        raise ValueError("Use a separate output directory for synthetic or subset processing.")
    records = {}
    outgoing.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restoration-", dir=outgoing.parent) as temporary:
        stage = Path(temporary)
        for pair in pairs:
            params = settings.parameters[pair.name]
            pair_model = settings.model_for(pair.name)
            paths = {key: stage / path for key, path in artifact_paths(pair.name, methods).items()}
            for path in paths.values():
                path.parent.mkdir(exist_ok=True)
            restored, timings, diagnostics = restore(pair.degraded.pixels, params, pair_model, methods)
            paths["original"].write_bytes(pair.original.original_bytes)
            paths["degraded"].write_bytes(pair.degraded.original_bytes)
            for method, pixels in restored.items():
                Image.fromarray(pixels).save(paths[method])
            panels = {"original": pair.original.pixels, "degraded": pair.degraded.pixels, **restored}
            suffix = "" if dataset == "homework" else f" ({dataset})"
            comparison_grid([(LABELS[key] + suffix, pixels) for key, pixels in panels.items()],
                            2).save(paths["comparison"])
            save_spectrum(paths["spectrum"], pair.name + suffix, diagnostics)
            records[pair.name] = {"source_sha256": pair.hashes, "parameters": asdict(params),
                                  "degradation": asdict(pair_model),
                                  "metrics": {key: measure(pair.original.pixels, pixels)
                                              for key, pixels in panels.items() if key != "original"},
                                  "runtime_ms": timings}
        write_summary(stage / SUMMARY_FILE, records)
        checksums = {path.relative_to(stage).as_posix(): file_hash(path)
                     for path in sorted(stage.rglob("*")) if path.is_file()}
        if file_hash(config) != config_hash:
            raise ValueError(f"Configuration changed during processing: {config}")
        result = {"schema": 1, "dataset": dataset, "degradation": asdict(model),
                  "noise": {"mean": 0, "std": 10, "variance": 100} if not synthetic else None,
                  "image_size": list(IMAGE_SIZE), "methods": list(methods), "images": records,
                  "config_sha256": config_hash, "files": checksums,
                  "source_sha256": processing_source_hash(Path(__file__).parent),
                  "processing_seconds": perf_counter() - start}
        (stage / RESULTS_FILE).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with output_lock(outgoing):
            for relative in (*checksums, RESULTS_FILE):
                target = outgoing / relative
                if target.resolve() != target or (target.exists() and not target.is_file()):
                    raise ValueError(f"Expected a regular output path: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
            # Publish the manifest last and remove the stale one before changing its files.
            (outgoing / RESULTS_FILE).unlink(missing_ok=True)
            for relative in (*checksums, RESULTS_FILE):
                os.replace(stage / relative, outgoing / relative)
    return result
