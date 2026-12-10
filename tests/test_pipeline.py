"""Check the supplied dataset, CLI, and manifest reproducibility."""

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from image_restoration.artifacts import verify_results
from image_restoration.cli import main
from image_restoration.config import load_config
from image_restoration.pipeline import (IMAGE_NAMES, OFFICIAL_HASHES, file_hash, read_input, run,
                                        validate_dataset, validate_inputs)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "HW3_test_image"
SELECTED = ROOT / "configs/selected.json"


@pytest.fixture
def synthetic(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    x = np.arange(512)[None, :]
    pixels = np.broadcast_to(((x + 57) % 256).astype(np.uint8), (512, 512))
    for name in ("synthetic-test.bmp", "synthetic-test_degradation.bmp"):
        Image.fromarray(pixels).save(incoming / name)
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"degradation": {"model": "identity"},
                                 "defaults": {"low_pass": "ideal", "cutoff": 400, "wiener_k": 0}}))
    return incoming, config


def test_verified_dataset_and_pairing_content():
    if not OFFICIAL.exists():
        pytest.skip("Local official BMPs are unavailable.")
    data = validate_dataset(OFFICIAL)
    assert set(data["pairs"]) == set(IMAGE_NAMES)
    assert {name: checksum for row in data["pairs"].values() for name, checksum in row.items()} == OFFICIAL_HASHES
    for i, row in enumerate(data["block_mean_correlation"]):
        assert np.argmax(row) == i
        assert row[i] > .99


def test_renamed_degraded_files_are_rejected(tmp_path):
    if not OFFICIAL.exists():
        pytest.skip("Local official BMPs are unavailable.")
    for name in OFFICIAL_HASHES:
        source = {"3-1_degradation.bmp": "3-2_degradation.bmp",
                  "3-2_degradation.bmp": "3-1_degradation.bmp"}.get(name, name)
        shutil.copyfile(OFFICIAL / source, tmp_path / name)
    with pytest.raises(ValueError, match="differs from the supplied"):
        validate_inputs(tmp_path)


def test_bmp_decode_dimensions_and_native_grayscale(tmp_path, synthetic):
    folder, _ = synthetic
    source = folder / "synthetic-test.bmp"
    pixels = read_input(source).pixels
    assert pixels.dtype == np.uint8 and pixels.shape == (512, 512)
    out = tmp_path / "other.bmp"
    Image.fromarray(pixels).save(out)
    np.testing.assert_array_equal(read_input(out).pixels, pixels)
    Image.new("L", (32, 32)).save(out)
    with pytest.raises(ValueError, match="size"):
        read_input(out)
    Image.new("RGB", (512, 512), (50, 1, 50)).save(out)
    with pytest.raises(ValueError, match="grayscale"):
        read_input(out)
    out.write_bytes(source.read_bytes()[:1200])
    with pytest.raises(ValueError, match="Invalid input"):
        read_input(out)


@pytest.mark.parametrize("payload", [
    '{"defaults":{"wiener_k":-1}}',
    '{"defaults":{"order":true}}',
    '{"defaults":{"cutoff":NaN}}',
    '{"images":{"bogus.bmp":{}}}',
    '{"defaults":{},"defaults":{}}',
    '{"degradation":{"model":"turbulence","parameter":0}}',
    '{"degradation":{"model":"turbulence","parameter":1,"verified":true}}',
    '{"degradation_overrides":{"3-1.bmp":0.1}}',
])
def test_config_rejects_invalid_values(tmp_path, payload):
    path = tmp_path / "settings.json"
    path.write_text(payload)
    with pytest.raises(ValueError, match="Invalid configuration"):
        load_config(path, IMAGE_NAMES)


def test_config_resolves_shared_and_pair_overrides():
    settings = load_config(SELECTED, IMAGE_NAMES)
    assert settings.parameters["3-1.bmp"].cutoff == 55
    assert settings.parameters["3-4.bmp"].cutoff == 60
    assert settings.parameters["3-2.bmp"].wiener_k == .02
    assert settings.model_for("3-2.bmp").parameter == settings.require_model().parameter


def test_cli_selects_method_and_records_untouched_bmps(tmp_path, synthetic):
    folder, config = synthetic
    output = tmp_path / "review"
    summary = tmp_path / "summary.json"
    assert main(["--input", str(folder), "--output", str(output), "--config", str(config),
                 "--synthetic", "--method", "inverse", "--summary", str(summary)]) == 0
    manifest = json.loads((output / "results.json").read_text())
    assert manifest["dataset"] == "synthetic" and manifest["methods"] == ["inverse"]
    assert (output / "original/synthetic-test.bmp").read_bytes() == (folder / "synthetic-test.bmp").read_bytes()
    result = manifest["images"]["synthetic-test.bmp"]["metrics"]["inverse"]
    assert result["mse"] == 0 and result["psnr_db"] is None
    assert json.loads(summary.read_text())["image_count"] == 1
    assert main(["--input", str(folder), "--output", str(tmp_path / "outputs"), "--config", str(config),
                 "--synthetic"]) == 1


def test_run_reproduces_images_and_quality_metrics(tmp_path, synthetic):
    folder, config = synthetic
    results = [run(folder, tmp_path / directory, config, synthetic=True) for directory in ("run-1", "run-2")]
    # CSV includes elapsed times, so compare the image artifacts and the deterministic metrics.
    images = [{path: digest for path, digest in row["files"].items() if not path.endswith(".csv")}
              for row in results]
    assert images[0] == images[1]
    a, b = (row["images"]["synthetic-test.bmp"]["metrics"] for row in results)
    assert a == b


def test_single_degraded_cli_does_not_read_original(tmp_path, synthetic):
    folder, config = synthetic
    source = folder / "synthetic-test_degradation.bmp"
    (folder / "synthetic-test.bmp").unlink()
    output = tmp_path / "one"
    assert main(["--degraded", str(source), "--pair", "3-1.bmp", "--method", "wiener",
                 "--output", str(output), "--config", str(config)]) == 0
    restored = Image.open(output / "synthetic-test_degradation_wiener.png")
    np.testing.assert_array_equal(np.asarray(restored), read_input(source).pixels)


def test_official_manifest_and_all_four_processed():
    if not (ROOT / "outputs/results.json").exists():
        pytest.skip("Generate the optional local homework outputs to verify the saved artifact set.")
    result = verify_results(ROOT, OFFICIAL, ROOT / "outputs", SELECTED)
    assert result["methods"] == ["inverse", "wiener"]
    for row in result["images"].values():
        assert row["metrics"]["inverse"]["mse"] < row["metrics"]["degraded"]["mse"]
        assert row["metrics"]["wiener"]["mse"] < row["metrics"]["degraded"]["mse"]
        assert row["runtime_ms"]["shared_fft_model"] > 0
    assert file_hash(ROOT / "outputs/summary.csv") == result["files"]["summary.csv"]
