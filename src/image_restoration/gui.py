"""Responsive Tkinter viewer with read-only saved results and background previews."""

from dataclasses import asdict, dataclass, replace
from io import BytesIO
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from threading import Thread
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .algorithms import LABELS, METHODS, restore
from .config import load_config
from .figures import save_spectrum
from .frequency_filters import LOW_PASS_TYPES
from .metrics import format_psnr, measure
from .pipeline import IMAGE_NAMES, RESULTS_FILE, artifact_paths, file_hash, read_pair, sha256


@dataclass(frozen=True)
class ViewerResult:
    images: dict[str, Image.Image]
    parameters: dict | None = None
    metrics: dict | None = None
    spectrum: Image.Image | None = None


class ImagePane(tk.Canvas):
    def __init__(self, parent, *, background="#101d2d", empty_text=""):
        super().__init__(parent, background=background, highlightthickness=0,
                         width=1, height=1, cursor="hand2")
        self.source = None
        self.photo = None
        self.item = self.create_image(0, 0)
        self.placeholder = self.create_text(0, 0, text=empty_text, fill="#243c53", justify="center")
        self.bind("<Configure>", self.draw)

    def set_image(self, source):
        self.source = source
        self.draw()

    def draw(self, _event=None):
        width, height = self.winfo_width(), self.winfo_height()
        self.coords(self.placeholder, width // 2, height // 2)
        self.itemconfigure(self.placeholder, width=max(1, width - 32),
                           state="normal" if self.source is None else "hidden")
        if self.source is None:
            self.itemconfigure(self.item, image="")
            self.photo = None
            return
        preview = self.source.copy()
        preview.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(preview, master=self)
        self.itemconfigure(self.item, image=self.photo)
        self.coords(self.item, width // 2, height // 2)


class RestorationViewer:
    def __init__(self, root, inputs: Path, output: Path, config: Path):
        self.root, self.inputs, self.output, self.config = root, inputs, output, config
        self.index = 0
        self.preview = {}
        self.in_flight = SimpleQueue()
        self.poll_id = None
        self.processing_name = None
        try:
            self.settings = load_config(config, IMAGE_NAMES)
            self.config_error = ""
        except ValueError as error:
            self.settings, self.config_error = None, str(error)
        try:
            manifest = json.loads((output / RESULTS_FILE).read_text(encoding="utf-8"))
            if manifest["config_sha256"] != file_hash(config):
                raise ValueError("Saved outputs use different settings.")
            self.manifest, self.saved_hashes = manifest["images"], manifest["files"]
            self.result_type = manifest["dataset"]
        except (OSError, ValueError, KeyError, TypeError):
            self.manifest, self.saved_hashes = {}, {}
            self.result_type = ""

        root.title("Image Restoration")
        root.minsize(720, 500)
        width = max(720, min(1240, root.winfo_screenwidth() - 80))
        height = max(500, min(1020, root.winfo_screenheight() - 95))
        root.geometry(f"{width}x{height}")
        root.configure(background="#e8edf3")
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.configure("Tile.TLabel", background="#203751", foreground="white", padding=(10, 6))
        style.configure("Toolbar.TFrame", background="#e8edf3")
        style.configure("Status.TLabel", background="#e8edf3", foreground="#243c53", padding=(2, 3))

        body = ttk.Frame(root, style="Toolbar.TFrame", padding=(14, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        controls = ttk.Frame(body, style="Toolbar.TFrame")
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(controls, text="Image pair", style="Status.TLabel").pack(side="left", padx=(0, 6))
        self.selector = ttk.Combobox(controls, values=IMAGE_NAMES, state="readonly", width=10)
        self.selector.pack(side="left")
        self.selector.bind("<<ComboboxSelected>>", lambda _event: self.show(self.selector.current()))
        self.previous_button = ttk.Button(controls, text="Previous", command=lambda: self.move(-1))
        self.previous_button.pack(side="left", padx=(8, 4))
        self.next_button = ttk.Button(controls, text="Next", command=lambda: self.move(1))
        self.next_button.pack(side="left")
        self.regenerate_button = ttk.Button(controls, text="Regenerate preview", command=self.regenerate)
        self.regenerate_button.pack(side="right", padx=6)
        root.bind("<Left>", lambda _event: self.keyboard_move(-1))
        root.bind("<Right>", lambda _event: self.keyboard_move(1))

        self.controls = ttk.Frame(body, style="Toolbar.TFrame")
        self.controls.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.fields = {}
        self.editors = []
        for label, key, width in (("Low-pass", "low_pass", 13), ("Cutoff (bins)", "cutoff", 7),
                                  ("Order", "order", 4), ("Wiener K", "wiener_k", 9)):
            ttk.Label(self.controls, text=label, style="Status.TLabel").pack(side="left", padx=(0, 4))
            variable = tk.StringVar(root)
            if key == "low_pass":
                field = ttk.Combobox(self.controls, textvariable=variable, values=LOW_PASS_TYPES,
                                     state="readonly", width=width)
            else:
                field = ttk.Entry(self.controls, textvariable=variable, width=width)
            field.pack(side="left", padx=(0, 12))
            self.fields[key] = variable
            self.editors.append(field)

        scroll_area = ttk.Frame(body, style="Toolbar.TFrame")
        scroll_area.grid(row=2, column=0, sticky="nsew")
        scroll_area.columnconfigure(0, weight=1)
        scroll_area.rowconfigure(0, weight=1)
        self.viewport = tk.Canvas(scroll_area, background="#e8edf3", highlightthickness=0,
                                  height=1, width=1, yscrollincrement=24)
        self.viewport.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(scroll_area, orient="vertical", command=self.viewport.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.viewport.configure(yscrollcommand=scrollbar.set)
        content = ttk.Frame(self.viewport, style="Toolbar.TFrame")
        content.columnconfigure(0, weight=1)
        self.content_item = self.viewport.create_window(0, 0, window=content, anchor="nw")
        content.bind("<Configure>", lambda event: self.viewport.configure(
            scrollregion=(0, 0, event.width, event.height)))
        self.viewport.bind("<Configure>", self.resize_content)
        root.bind("<MouseWheel>", self.scroll_content)
        root.bind("<Button-4>", self.scroll_content)
        root.bind("<Button-5>", self.scroll_content)

        self.image_grid = ttk.Frame(content, style="Toolbar.TFrame")
        self.image_grid.grid(row=0, column=0, sticky="ew")
        self.image_grid.grid_propagate(False)
        self.panes = {}
        for index, (key, label) in enumerate(LABELS.items()):
            row, col = divmod(index, 2)
            self.image_grid.rowconfigure(row, weight=1, uniform="images")
            self.image_grid.columnconfigure(col, weight=1, uniform="images")
            tile = ttk.Frame(self.image_grid)
            tile.grid(row=row, column=col, sticky="nsew", padx=4, pady=4)
            ttk.Label(tile, text=label, style="Tile.TLabel").pack(fill="x")
            pane = ImagePane(tile)
            pane.pack(fill="both", expand=True)
            pane.bind("<Double-Button-1>", lambda _event, k=key: self.inspect_tile(k))
            self.panes[key] = pane

        self.spectrum = ImagePane(content, background="white",
                                  empty_text="Frequency plots unavailable. Select Regenerate preview to create them.")
        self.spectrum.grid(row=1, column=0, sticky="ew", padx=4, pady=(4, 0))
        self.spectrum.bind("<Double-Button-1>", lambda _event: self.inspect_spectrum())

        self.parameters = tk.StringVar(root)
        self.status = tk.StringVar(root)
        params_label = ttk.Label(body, textvariable=self.parameters, style="Status.TLabel")
        params_label.grid(row=3, column=0, sticky="ew", pady=(5, 0))
        body.bind("<Configure>", lambda event: params_label.configure(wraplength=max(120, event.width - 32)))
        ttk.Label(body, textvariable=self.status, style="Status.TLabel").grid(row=4, column=0, sticky="ew")
        self.show(0)

    def resize_content(self, event):
        self.viewport.itemconfigure(self.content_item, width=event.width)
        # Show both image rows at normal window sizes. At smaller sizes,
        # scroll before shrinking the grid below its minimum.
        plot_width = min(1060, max(1, event.width - 8))
        plot_height = round(plot_width * 3.8 / 10.6)
        self.spectrum.configure(height=plot_height)
        self.image_grid.configure(height=max(420, min(910, round(event.width * .78), event.height - 4)))

    def scroll_content(self, event):
        if event.widget is self.selector:
            return
        if event.num in (4, 5):
            steps = -1 if event.num == 4 else 1
        elif event.delta:
            steps = (-1 if event.delta > 0 else 1) * max(1, abs(event.delta) // 120)
        else:
            return
        self.viewport.yview_scroll(3 * steps, "units")
        return "break"

    @property
    def name(self):
        return IMAGE_NAMES[self.index]

    def keyboard_move(self, delta):
        self.move(delta)
        return "break"

    def move(self, delta):
        self.show((self.index + delta) % len(IMAGE_NAMES))

    def read_saved(self, relative):
        data = (self.output / relative).read_bytes()
        if sha256(data) != self.saved_hashes.get(relative):
            raise ValueError(f"Saved output differs from its manifest: {relative}")
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG: {relative}")
            return image.copy()

    def load_saved(self, pair):
        images = {"original": Image.fromarray(pair.original.pixels),
                  "degraded": Image.fromarray(pair.degraded.pixels)}
        baseline = {"degraded": measure(pair.original.pixels, pair.degraded.pixels)}
        view = ViewerResult(images, metrics=baseline)
        record = self.manifest.get(pair.name, {})
        if not self.settings or not self.settings.degradation:
            return view, self.config_error or "Degradation formula or parameter is unavailable."
        if record.get("source_sha256") != pair.hashes:
            return view, "Select Regenerate preview to restore this pair."
        paths = artifact_paths(pair.name)
        try:
            for method in METHODS:
                if method in record["metrics"]:
                    images[method] = self.read_saved(paths[method])
        except (OSError, ValueError, KeyError) as error:
            return view, f"Saved results unavailable. {error}"
        try:
            spectrum = self.read_saved(paths["spectrum"])
            description = "Saved results"
        except (OSError, ValueError):
            spectrum, description = None, "Saved results · Frequency plots unavailable"
        if self.result_type != "homework":
            description += f" ({self.result_type})"
        return ViewerResult(images, record["parameters"], record["metrics"], spectrum), description

    def show(self, index):
        self.index = index
        self.selector.current(index)
        name = self.name
        if self.settings:
            p = self.settings.parameters[name]
            values = self.preview[name].parameters if name in self.preview else asdict(p)
            for key, variable in self.fields.items():
                variable.set(values[key])
        restore_enabled = self.settings is not None and self.settings.degradation is not None
        self.regenerate_button.state(["!disabled"] if restore_enabled and self.poll_id is None else ["disabled"])
        try:
            if name in self.preview:
                view, description = self.preview[name], "In-memory preview"
            else:
                view, description = self.load_saved(read_pair(self.inputs, name))
        except (OSError, ValueError, KeyError, TypeError) as error:
            view, description = ViewerResult({}), str(error)
        self.display(view)
        if name == self.processing_name:
            description = "Computing preview…"
        self.status.set(f"{index + 1} / {len(IMAGE_NAMES)}   ·   {name}   ·   {description}")

    def display(self, view):
        for key, pane in self.panes.items():
            pane.set_image(view.images.get(key))
        self.spectrum.set_image(view.spectrum)
        lines = []
        if self.settings and self.settings.degradation is not None:
            model = self.settings.model_for(self.name)
            parameter = "" if model.parameter is None else f" k = {model.parameter:.8g}"
            text = f"Degradation: {model.model}{parameter} ({model.units})"
            if view.parameters:
                p = view.parameters
                text += f"   |   Shown LPF: {p['low_pass']} D0={p['cutoff']:g} bins"
                if p["low_pass"] == "butterworth":
                    text += f", order {p['order']}"
                text += f"   |   Shown Wiener K={p['wiener_k']:g}"
            lines.append(text)
        if view.metrics:
            for key, name in (("degraded", "Degraded"), ("inverse", "Inverse + LPF"), ("wiener", "Wiener")):
                if key in view.metrics:
                    m = view.metrics[key]
                    lines.append(f"{name}: MSE {m['mse']:.2f} / PSNR {format_psnr(m['psnr_db'])} dB")
        self.parameters.set("   |   ".join(lines))

    def regenerate(self):
        if self.poll_id is not None or not self.settings:
            return
        name = self.name
        try:
            params = replace(self.settings.parameters[name], low_pass=self.fields["low_pass"].get(),
                             cutoff=float(self.fields["cutoff"].get()), order=int(self.fields["order"].get()),
                             wiener_k=float(self.fields["wiener_k"].get()))
            model = self.settings.model_for(name)
        except ValueError as error:
            self.status.set(f"{name}   ·   Invalid preview settings: {error}")
            return
        self.processing_name = name
        self.regenerate_button.state(["disabled"])
        self.status.set(f"{name}   ·   Computing preview…")
        Thread(target=self.generate_worker, args=(name, params, model), daemon=True).start()
        self.poll_id = self.root.after(60, self.poll)

    def generate_worker(self, name, params, model):
        try:
            pair = read_pair(self.inputs, name)
            pixels, _, diagnostics = restore(pair.degraded.pixels, params, model)
            all_pixels = {"original": pair.original.pixels, "degraded": pair.degraded.pixels, **pixels}
            images = {key: Image.fromarray(image) for key, image in all_pixels.items()}
            metrics = {key: measure(pair.original.pixels, image) for key, image in all_pixels.items()
                       if key != "original"}
            with TemporaryDirectory(prefix="restoration-preview-") as directory:
                path = Path(directory) / "spectrum.png"
                save_spectrum(path, name, diagnostics)
                with Image.open(path) as figure:
                    spectrum = figure.copy()
            self.in_flight.put((name, ViewerResult(images, asdict(params), metrics, spectrum), None))
        except Exception as error:
            self.in_flight.put((name, None, str(error)))

    def poll(self):
        try:
            name, view, error = self.in_flight.get_nowait()
        except Empty:
            self.poll_id = self.root.after(60, self.poll)
            return
        self.poll_id = None
        self.processing_name = None
        self.regenerate_button.state(["!disabled"])
        if error is None:
            self.preview[name] = view
        if name == self.name:
            if error is None:
                self.show(self.index)
            else:
                self.status.set(f"{name}   ·   Preview failed: {error}")

    def inspect_tile(self, key):
        image = self.panes[key].source
        if image is not None:
            self.inspect(image, f"{self.name} · {LABELS[key]}")

    def inspect_spectrum(self):
        if self.spectrum.source is not None:
            self.inspect(self.spectrum.source, f"{self.name} · Spectrum and filter gains")

    def inspect(self, image, title):
        window = tk.Toplevel(self.root)
        window.title(title)
        width = min(image.width, max(1, self.root.winfo_screenwidth() - 120))
        height = min(image.height, max(1, self.root.winfo_screenheight() - 170))
        canvas = tk.Canvas(window, width=width, height=height,
                           scrollregion=(0, 0, image.width, image.height), highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        horizontal = ttk.Scrollbar(window, orient="horizontal", command=canvas.xview)
        vertical = ttk.Scrollbar(window, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical.grid(row=0, column=1, sticky="ns")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        canvas.photo = ImageTk.PhotoImage(image, master=window)
        canvas.create_image(0, 0, image=canvas.photo, anchor="nw")

    def close(self):
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
        self.root.destroy()


def launch(inputs: Path, output: Path, config: Path) -> int:
    root = tk.Tk()
    RestorationViewer(root, inputs, output, config)
    root.mainloop()
    return 0
