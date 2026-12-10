"""Adapt HW2 archive and stale-artifact checks."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from image_restoration.artifacts import verify_results
from scripts.build_submission import file_map, stage_submission, verify_zip
from image_restoration.pipeline import file_hash


def test_archive_contents_and_existing_submission_preservation(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text("verified data", encoding="utf-8")
    files = {Path("outputs/result.txt"): first}
    directory = tmp_path / "deliveries"
    target = stage_submission(directory, "example", files)
    verify_zip(target, "example", {"outputs/result.txt": file_hash(first)})
    first_hash = file_hash(target)
    assert stage_submission(directory, "example", files) == target
    first.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing submission differs"):
        stage_submission(directory, "example", files)
    assert file_hash(target) == first_hash


def test_verify_zip_rejects_wrong_path_and_hash(tmp_path):
    archive = tmp_path / "wrong.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as stream:
        stream.writestr("example/file.txt", "wrong")
    with pytest.raises(ValueError, match="layout"):
        verify_zip(archive, "example", {"other.txt": "wrong"})
    with pytest.raises(ValueError, match="differs"):
        verify_zip(archive, "example", {"file.txt": "wrong"})


def test_non_homework_result_cannot_pass_verifier(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / "HW3_test_image").exists():
        pytest.skip("Local official BMPs are unavailable.")
    (tmp_path / "results.json").write_text('{"schema": 1, "dataset": "synthetic"}')
    with pytest.raises(ValueError, match="full homework results"):
        verify_results(root, root / "HW3_test_image", tmp_path, root / "configs/selected.json")


def test_file_map_covers_both_halves_of_dataset_and_evidence(tmp_path):
    files = file_map(tmp_path, tmp_path / "input", tmp_path / "output", tmp_path / "student.json",
                     {"files": {"summary.csv": "unused"}}, ["model_fit.json"])
    images = {p.name for p in files if p.parent == Path("HW3_test_image")}
    assert images == {f"3-{i}{suffix}.bmp" for i in range(1, 5) for suffix in ("", "_degradation")}
    assert Path("outputs/model_fit.json") in files
    assert Path("source/configs/selected.json") in files
