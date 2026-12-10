"""Exercise the real Tkinter viewer, including a preview finishing after navigation."""

import json
from pathlib import Path
from time import monotonic, sleep
import tkinter as tk

import numpy as np
from PIL import Image
import pytest

from image_restoration.figures import save_spectrum
from image_restoration.gui import RestorationViewer, split_frequency_figure

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkinter window unavailable: {error}")
    yield root
    root.destroy()


def test_frequency_figure_has_separate_native_pixel_crops(tmp_path):
    path = tmp_path / "combined.png"
    spectrum = np.random.default_rng(42).uniform(10, 200, size=(64, 64))
    save_spectrum(path, "Synthetic", {"spectrum": spectrum, "inverse": np.eye(64) * 1e6})
    original_bytes = path.read_bytes()
    with Image.open(path) as figure:
        plots = split_frequency_figure(figure)
        assert set(plots) == {"spectrum", "responses"}
        assert sum(plot.width for plot in plots.values()) <= figure.width
        assert all(0 < plot.height < figure.height for plot in plots.values())
    assert plots["spectrum"].width < plots["responses"].width
    for key, expected_bands in (("spectrum", 2), ("responses", 0)):
        # A heatmap and its colorbar each occupy a tall, separate color band.
        rgb = np.asarray(plots[key])
        tall_color_bands = (np.ptp(rgb, axis=2) > 12).mean(axis=0) > .6
        assert (np.count_nonzero(np.diff(np.r_[False, tall_color_bands, False]))
                == 2 * expected_bands)
    assert path.read_bytes() == original_bytes


def test_layout_has_two_rows_and_three_columns_and_scrolls(tk_root, tmp_path):
    viewer = RestorationViewer(tk_root, tmp_path / "input", tmp_path / "output",
                               ROOT / "configs/selected.json")
    tk_root.geometry("1280x750")
    tk_root.update()
    positions = {key: (pane.master.grid_info()["row"], pane.master.grid_info()["column"])
                 for key, pane in viewer.panes.items()}
    assert positions == {"original": (0, 0), "degraded": (0, 1), "spectrum": (0, 2),
                         "inverse": (1, 0), "wiener": (1, 1), "responses": (1, 2)}
    assert viewer.viewport.xview() == viewer.viewport.yview() == (0.0, 1.0)
    assert viewer.panes["spectrum"].winfo_width() == viewer.panes["responses"].winfo_width()
    assert viewer.panes["spectrum"].winfo_height() == viewer.panes["original"].winfo_height()
    tk_root.geometry("820x510")
    tk_root.update()
    assert viewer.horizontal_scrollbar.winfo_ismapped()
    assert viewer.viewport.xview()[1] < 1.0 and viewer.viewport.yview()[1] < 1.0


def test_navigation_preview_and_native_inspection(tk_root):
    saved_path = ROOT / "outputs/results.json"
    if not saved_path.exists():
        pytest.skip("Generate the local homework outputs to test loading saved results.")
    saved_bytes = saved_path.read_bytes()
    root = tk_root
    viewer = None
    try:
        root.withdraw()
        viewer = RestorationViewer(root, ROOT / "HW3_test_image", ROOT / "outputs",
                                   ROOT / "configs/selected.json")
        assert "Saved results" in viewer.status.get()
        assert all(viewer.panes[key].source.size == (512, 512)
                   for key in ("original", "degraded", "inverse", "wiener"))
        def shown():
            return tuple(viewer.panes[key].source for key in ("wiener", "spectrum", "responses"))

        saved = shown()
        assert all(image is not None for image in saved)
        path = "spectra/3-1_spectrum.png"
        checksum = viewer.saved_hashes[path]
        viewer.saved_hashes[path] = "invalid checksum"
        viewer.show(0)
        assert shown()[0] is not None and shown()[1:] == (None, None)
        assert "Frequency plots unavailable" in viewer.status.get()
        viewer.saved_hashes[path] = checksum
        viewer.show(0)
        assert "MSE" in viewer.parameters.get()
        viewer.fields["wiener_k"].set("0.08")
        viewer.regenerate()
        viewer.next_button.invoke()
        assert viewer.name == "3-2.bmp"
        shown_elsewhere = shown()
        assert all(a.tobytes() != b.tobytes() for a, b in zip(shown_elsewhere, saved))
        deadline = monotonic() + 12
        while viewer.poll_id is not None and monotonic() < deadline:
            root.update()
            sleep(.02)
        assert viewer.poll_id is None
        assert all(a is b for a, b in zip(shown(), shown_elsewhere))
        viewer.keyboard_move(-1)
        assert viewer.name == "3-1.bmp"
        assert "In-memory preview" in viewer.status.get()
        assert "Wiener K=0.08" in viewer.parameters.get()
        assert all(image is viewer.preview["3-1.bmp"].images[key]
                   for key, image in zip(("wiener", "spectrum", "responses"), shown()))
        assert shown()[2].tobytes() != saved[2].tobytes()
        for key in ("original", "spectrum", "responses"):
            viewer.inspect_tile(key)
        root.update_idletasks()
        windows = {child.title(): child for child in root.winfo_children() if isinstance(child, tk.Toplevel)}
        for key, label in (("original", "Original Image"), ("spectrum", "Degraded Spectrum"),
                           ("responses", "Frequency Responses")):
            canvas = next(child for child in windows[f"3-1.bmp · {label}"].winfo_children()
                          if isinstance(child, tk.Canvas))
            assert canvas.photo.width() == viewer.panes[key].source.width
            assert canvas.photo.height() == viewer.panes[key].source.height
        assert saved_path.read_bytes() == saved_bytes
        assert json.loads(saved_bytes)["images"]["3-1.bmp"]["parameters"]["wiener_k"] == .015
    finally:
        if viewer is not None and viewer.poll_id is not None:
            root.after_cancel(viewer.poll_id)
