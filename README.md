# Image Restoration

Image Processing Homework #3. This Python 3.12 project restores four 512 × 512 grayscale BMPs with direct inverse filtering plus a low-pass filter and minimum mean-square error (Wiener) filtering. The batch saves native-size results, comparison grids, frequency plots, and error metrics.

## Run on Windows

Install [uv](https://docs.astral.sh/uv/) and run these commands from the project root in PowerShell.

```powershell
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

The tests generate their own synthetic BMPs and run from a public checkout. Tests that validate the course dataset, saved artifacts, or the viewer against those artifacts skip when the corresponding local files are absent.

For the homework run, put the eight course BMPs in `HW3_test_image/` and run the following commands.

```powershell
uv run --locked python -m image_restoration --input HW3_test_image --output outputs
uv run --locked python run_homework.py
```

Each original `3-1.bmp` through `3-4.bmp` is paired with its corresponding `3-*_degradation.bmp`. The CLI checks BMP readability, dimensions, 8-bit grayscale samples, and each member's SHA-256 against the downloaded course ZIP. Use `--validate-only` to see pairing correlations, hashes, and baseline metrics.

The module defaults to CLI mode. The launcher and executable open the GUI with no arguments. Both support `--gui`, `--cli`, `--input`, `--output`, `--config`, and `--help`. For a subset, pass `--method inverse` or `--method wiener` and a separate output directory. To restore using only degraded pixels and the settings for a particular pair, use this command.

```powershell
uv run --locked python -m image_restoration --degraded HW3_test_image/3-1_degradation.bmp --pair 3-1.bmp --output outputs/single
```

Source mode resolves default inputs and configuration relative to the project. Frozen mode checks beside the executable, in the project when launched from `dist/`, then in the bundle. CLI output defaults to the current directory's `outputs` in source mode and to an `outputs` directory beside the executable in frozen mode.

### Desktop viewer

The 2 × 3 grid places the original and degraded images above the inverse + low-pass and Wiener results. The right column shows the degraded spectrum above the frequency responses. Navigate with the dropdown, Previous/Next, or Left/Right. The viewer preserves aspect ratios and supports scrolling in smaller windows. Double-click any image or plot to inspect it at its native resolution. The status area shows the displayed parameters, MSE, and PSNR.

Change the low-pass family, cutoff, Butterworth order, or Wiener K and select **Regenerate preview**. A background thread computes a preview for the requested pair. The viewer caches previews by pair and keeps the saved results intact.

## Methods

| Method | Definition |
| --- | --- |
| Degradation | `G = HF + N` with `H = exp[-k(u² + v²)^(5/6)]` and zero-mean Gaussian spatial noise with standard deviation 10 gray levels. |
| Inverse + LPF | Apply `P/H` where P is positive and the magnitude of H meets the numerical floor. |
| Wiener | Apply `conj(H) / (abs(H)^2 + K)` with a denominator floor. |

Chapter 5 uses distances in DFT bins relative to DC. The implementation uses signed unshifted bins, native-size periodic boundaries, float64 spatial arithmetic, and complex128 spectral arithmetic. The forward transform is unscaled. Each inverse transform axis divides by its length. The core implements bit reversal, butterflies, twiddles, coordinate construction and shifting, restoration filters, clipping and round-half-up, MSE, and PSNR from elementary operations. The noise variance of 100 is in squared gray levels. Wiener K is a dimensionless power ratio. Turbulence k has units of bins^(-5/3).

The inverse path skips bins where the low-pass gain is zero or `abs(H) < min_h`. The Wiener path uses a constant K to approximate the noise-to-signal power ratio and skips bins where the denominator is below `min_h ** 2`. The two-dimensional transform applies the same radix-2 stages to each axis. Input dimensions must be powers of two.

### Model fit and parameter trials

```powershell
uv run --locked python scripts/estimate_degradation.py
uv run --locked python scripts/compare_parameters.py
```

The estimator compares pooled and per-image k values under Gaussian likelihoods with quantization and censoring at 0 and 255. The better-fitting floor model gives a pooled estimate of `0.002497181692`. Both quantizers and the shared-versus-separate comparison are recorded in `outputs/model_fit.json`.

The sweep evaluates 175 inverse low-pass combinations and 27 Wiener constants per pair. It chooses the lowest measured MSE for each method and image. `configs/selected.json` holds the fixed degradation, common defaults, and image overrides. Original pixels support calibration, parameter selection, evaluation, and display. The restoration function takes only degraded pixels and settings.

The batch saves hashes, settings, metrics, and timings in `outputs/results.json` and `outputs/summary.csv`. The sweep saves comparison sheets and CSV and JSON scores in `outputs/parameter_trials/`. Image bytes and metrics can be reproduced within the locked environment. Elapsed times vary. Synthetic and provisional runs use separate output locations and cannot pass homework packaging checks.

## Build the report, executable, and ZIP

Create `report/student.json` locally with `name`, `student_id`, and `due_date` strings. Add `submission_date` once known. Build after generating the full batch, model fit, and trial sheets.

```powershell
uv run --locked python report/build_report.py
uv run --locked python -m PyInstaller --noconfirm --clean ImageRestoration.spec
uv run --locked python scripts/build_submission.py
```

`report/Image_Restoration_Report.pdf` follows Chapter 0, page 11 and embeds Microsoft JhengHei. The report generator accepts `--font` and `--bold-font`. The report includes the calibration, results, and AI-use disclosure.

The one-file Windows executable is `dist/ImageRestoration.exe`. It bundles the verified course images, configuration, and batch results for local submission. To test the bundle separately from the project, copy the executable to a clean directory, open PowerShell there, and run the following.

```powershell
$exe = (Resolve-Path .\ImageRestoration.exe).Path
$p = Start-Process -FilePath $exe -ArgumentList '--cli','--summary','frozen-summary.json' -Wait -PassThru
$p.ExitCode
Get-Content -LiteralPath .\frozen-summary.json
```

Packaging checks the cover, PDF and executable fingerprints, embedded assets, and the CRC and SHA-256 of the extracted ZIP. It generates `submission/<student-id>/` and `submission/<student-id>.zip`. Use a fresh `--destination` to review a different version beside an existing package. To regenerate the PDF of an extracted package, run from `source/`.

```powershell
uv sync --locked --python 3.12
uv run --locked python report/build_report.py --input ../HW3_test_image --outputs ../outputs --output ../Image_Restoration_Report.pdf
```

The course images, derived outputs, local cover metadata, PDF, executable, and submission archive are Git-ignored. This project adapts HW2's manual FFT, src layout, uv setup, Tkinter viewer, comparison sheets, Agg charts, ReportLab layout, PyInstaller launcher and spec, direct DFT tests, and ZIP verification. [HW2 reference at 265c1ed](https://github.com/whoami13579/Image_Processing_Image_Sharpening/tree/265c1edbc0e0fe94e5c31bd91cdb5032888165f3)
