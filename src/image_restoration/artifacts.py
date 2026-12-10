"""Shared checks for the report, executable, and submission builders."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import re

from PIL import Image

from .algorithms import METHODS
from .config import load_config
from .pipeline import (IMAGE_NAMES, IMAGE_SIZE, RESULTS_FILE, SUMMARY_FILE, artifact_paths,
                       dataset_label, file_hash, processing_source_hash, sha256, validate_inputs)

PDF_NAME = "Image_Restoration_Report.pdf"
EXE_NAME = "ImageRestoration.exe"
BUNDLE_INFO = "_build_manifest.json"


def verify_results(project: Path, inputs: Path, outputs: Path, config: Path) -> dict:
    manifest = json.loads((outputs / RESULTS_FILE).read_text(encoding="utf-8"))
    pairs = validate_inputs(inputs)
    settings = load_config(config, IMAGE_NAMES)
    model = settings.require_model()
    source = processing_source_hash(project / "src/image_restoration")
    if (manifest.get("schema") != 1 or manifest.get("dataset") != "homework"
            or dataset_label(model) != "homework" or manifest.get("degradation") != asdict(model)
            or manifest.get("methods") != list(METHODS) or manifest.get("image_size") != list(IMAGE_SIZE)
            or set(manifest.get("images", {})) != set(IMAGE_NAMES)
            or manifest.get("config_sha256") != file_hash(config)
            or manifest.get("source_sha256") != source):
        raise ValueError("Current full homework results are required. Regenerate outputs with the selected JSON.")
    expected = {SUMMARY_FILE}
    for pair in pairs:
        record = manifest["images"][pair.name]
        paths = artifact_paths(pair.name)
        if (record["source_sha256"] != pair.hashes
                or record["parameters"] != asdict(settings.parameters[pair.name])
                or record["degradation"] != asdict(settings.model_for(pair.name))):
            raise ValueError(f"Input or parameter mismatch in results for {pair.name}.")
        expected.update(paths.values())
        for key in ("original", "degraded"):
            if file_hash(outputs / paths[key]) != getattr(pair, key).checksum:
                raise ValueError(f"Saved official BMP differs for {pair.name}.")
        for key in (*METHODS, "comparison", "spectrum"):
            with Image.open(outputs / paths[key]) as png:
                if png.format != "PNG" or (key in METHODS and (png.size, png.mode) != (IMAGE_SIZE, "L")):
                    raise ValueError(f"Invalid saved image: {paths[key]}")
                png.verify()
    verify_hashes(outputs, manifest.get("files", {}), expected)
    return manifest


def verify_hashes(folder, hashes, expected):
    if set(hashes) != expected:
        raise ValueError("The manifest does not list the complete set of expected artifacts.")
    for relative, checksum in hashes.items():
        if file_hash(folder / relative) != checksum:
            raise ValueError(f"Saved file differs from its manifest: {relative}")


def verify_report_evidence(project, outputs, results):
    fit_path = outputs / "model_fit.json"
    trials_folder = outputs / "parameter_trials"
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    trials = json.loads((trials_folder / "trials.json").read_text(encoding="utf-8"))
    if (fit["fit_source_sha256"] != file_hash(project / "scripts/estimate_degradation.py")
            or trials["sweep_source_sha256"] != file_hash(project / "scripts/compare_parameters.py")
            or trials["processing_sha256"] != results["source_sha256"]
            or trials["config_sha256"] != results["config_sha256"]):
        raise ValueError("Re-run the degradation fit and parameter comparison for the current report.")
    verify_hashes(trials_folder, trials["files"],
                  {"trials.csv", *(f"{Path(name).stem}_{method}_trials.png"
                                   for name in IMAGE_NAMES for method in METHODS)})
    for name, row in results["images"].items():
        if any(item[name]["input_hashes"] != row["source_sha256"]
               for item in (fit["images"], fit["floor_sensitivity"]["images"], trials["images"])):
            raise ValueError(f"Model fit or parameter sweep uses different inputs for {name}.")
        if not math.isclose(row["degradation"]["parameter"], fit["floor_sensitivity"]["pooled_k"],
                            rel_tol=1e-7):
            raise ValueError("The selected k does not match the pooled floor-likelihood fit.")
        for method in METHODS:
            p = trials["images"][name][method]["selected"]
            if p["parameters"] != row["parameters"] or p["image_mse"] != row["metrics"][method]["mse"]:
                raise ValueError(f"Parameter sweep and saved {method} output differ for {name}.")
    return fit, trials, ["model_fit.json", "parameter_trials/trials.json",
                         *(f"parameter_trials/{relative}" for relative in trials["files"])]


def file_set_hash(paths) -> str:
    return sha256(b"".join(bytes.fromhex(file_hash(path)) for path in paths))


def pdf_subject(project: Path, outputs: Path, student_file: Path) -> str:
    paths = (project / "report/report.md", project / "report/build_report.py",
             outputs / RESULTS_FILE, outputs / "model_fit.json", outputs / "parameter_trials/trials.json",
             student_file)
    return "HW3 " + file_set_hash(paths)


def executable_source_hash(project: Path) -> str:
    paths = [project / name for name in ("run_homework.py", "ImageRestoration.spec",
                                        "pyproject.toml", "uv.lock")]
    paths.extend(sorted((project / "src/image_restoration").glob("*.py")))
    return file_set_hash(paths)


def read_student(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(data, dict) or not isinstance(data.get("name"), str) or not data["name"].strip()
            or not isinstance(data.get("student_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", data["student_id"])
            or any(not isinstance(data.get(key, ""), str) for key in ("due_date", "submission_date"))):
        raise ValueError("Student metadata requires a name, a valid student_id, and optional date strings.")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)),
                *(f"LPT{n}" for n in range(1, 10))}
    if data["student_id"].upper() in reserved:
        raise ValueError("Student ID cannot be a reserved Windows filename.")
    return data
