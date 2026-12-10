"""Native-resolution comparison layouts and frequency-response plots."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fourier import center_spectrum


def comparison_grid(panels, columns: int) -> Image.Image:
    """Paste each image at its exact pixel size with a readable header."""
    panels = list(panels)
    height, width = panels[0][1].shape
    label_height, gap = 36, 12
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (gap + columns * (width + gap),
                               gap + rows * (height + label_height + gap)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=21)
    for index, (label, pixels) in enumerate(panels):
        row, col = divmod(index, columns)
        x = gap + col * (width + gap)
        y = gap + row * (height + label_height + gap)
        draw.rectangle((x, y, x + width - 1, y + label_height - 1), fill="#182c40")
        draw.text((x + 10, y + label_height // 2), label, fill="white", font=font, anchor="lm")
        canvas.paste(Image.fromarray(pixels), (x, y + label_height))
    return canvas



def save_spectrum(path: Path, name: str, diagnostics: dict) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    log_magnitude = np.log1p(np.abs(center_spectrum(diagnostics["spectrum"])))
    figure = Figure(figsize=(10.6, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    spectrum_ax, gain_ax = figure.subplots(1, 2)
    height, width = log_magnitude.shape
    spectrum = spectrum_ax.imshow(
        log_magnitude, cmap="magma", origin="lower",
        extent=(-width // 2 - .5, width // 2 - .5, -height // 2 - .5, height // 2 - .5),
    )
    spectrum_ax.set(title="Degraded spectrum: log(1 + |G|)", xlabel="Horizontal frequency (bins)",
                    ylabel="Vertical frequency (bins)")
    figure.colorbar(spectrum, ax=spectrum_ax, fraction=.045, pad=.04)
    styles = (("degradation", "#394861", "--", "|H|"), ("low_pass", "#318457", "-", "LPF"),
              ("inverse", "#21659b", "-", "|LPF / H|"), ("wiener", "#ad532d", "-", "|Wiener|"))
    bins = np.arange(width // 2 + 1)
    for key, color, line, label in styles:
        if key in diagnostics:
            gain_ax.plot(bins, np.abs(diagnostics[key][0, bins]), color=color, linestyle=line,
                         label=label, linewidth=1.5)
    gain_ax.set(title="Responses along vertical frequency = 0", xlabel="Horizontal frequency (bins)",
                ylabel="Amplitude gain", xlim=(0, width // 2))
    gain_ax.grid(alpha=.2)
    handles, _ = gain_ax.get_legend_handles_labels()
    if handles:
        gain_ax.legend(fontsize=8)
    figure.suptitle(name, fontsize=13, fontweight="bold")
    figure.savefig(path, dpi=140)
