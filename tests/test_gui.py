"""Exercise the real Tkinter viewer, including a preview finishing after navigation."""

import json
from pathlib import Path
from time import monotonic, sleep
import tkinter as tk

import pytest

from image_restoration.gui import RestorationViewer

ROOT = Path(__file__).resolve().parents[1]


def test_navigation_preview_and_native_inspection():
    saved_path = ROOT / "outputs/results.json"
    if not saved_path.exists():
        pytest.skip("Generate the local homework outputs to test loading saved results.")
    saved_bytes = saved_path.read_bytes()
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkinter window unavailable: {error}")
    viewer = None
    try:
        root.withdraw()
        viewer = RestorationViewer(root, ROOT / "HW3_test_image", ROOT / "outputs",
                                   ROOT / "configs/selected.json")
        assert "Saved results" in viewer.status.get()
        assert all(pane.source.size == (512, 512) for pane in viewer.panes.values())
        assert viewer.spectrum.source is not None
        assert "MSE" in viewer.parameters.get()
        viewer.fields["wiener_k"].set("0.08")
        viewer.regenerate()
        viewer.next_button.invoke()
        assert viewer.name == "3-2.bmp"
        shown_elsewhere = viewer.panes["wiener"].source
        deadline = monotonic() + 12
        while viewer.poll_id is not None and monotonic() < deadline:
            root.update()
            sleep(.02)
        assert viewer.poll_id is None
        assert viewer.panes["wiener"].source is shown_elsewhere
        viewer.keyboard_move(-1)
        assert viewer.name == "3-1.bmp"
        assert "In-memory preview" in viewer.status.get()
        assert "Wiener K=0.08" in viewer.parameters.get()
        viewer.inspect_tile("original")
        root.update_idletasks()
        assert any(isinstance(child, tk.Toplevel) for child in root.winfo_children())
        assert saved_path.read_bytes() == saved_bytes
        assert json.loads(saved_bytes)["images"]["3-1.bmp"]["parameters"]["wiener_k"] == .015
    finally:
        if viewer is None:
            root.destroy()
        else:
            viewer.close()
