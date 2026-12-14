# SIMD Blend Modes

This project reimplements the blend modes from [`blend_modes`](https://github.com/flrs/blend_modes) with C kernels and SIMD
(SSE4.2/AVX2) acceleration. It supports uint8 and float32 NumPy inputs in the range 0..255
and returns output dtype/channel count matching the background image. Missing alpha channels
are treated as fully opaque (255). Opacity defaults to 1.0.

This is mostly intended to be a mostly drop-in replacement, but with a more permissive 
API that allows you to go faster if you don't need FP32 arrays or the information of an
Alpha channel for some layers.

## Build and Install

### General

```bash
pip install simd-blend-modes
```

### Development

```bash
pip install -r requirements-dev.txt
pip install -e .
```

## Usage

```python
import numpy as np
import simd_blend_modes as sbm

background = np.zeros((512, 512, 4), dtype=np.uint8)
foreground = np.zeros((512, 512, 4), dtype=np.uint8)

out = sbm.screen(background, foreground, 0.5)
```

Inputs:

- Dtypes: `np.uint8` or `np.float32` only.
- Value range: 0..255 for both dtypes.
  - Float32 inputs should also use `0..255`; normalized `0..1` float inputs are not supported.
- Shapes: `H x W x C` with `C` = 3 (RGB) or 4 (RGBA).
- Output: dtype and channel count match the background image.
- Alpha: if a source is RGB (3 channels), alpha is treated as 255 (fully opaque).
- Opacity: the third argument is optional; defaults to `1.0`.

Supported blend modes:

- Basic blend modes
  - [`normal`](https://en.wikipedia.org/wiki/Blend_modes#Normal_blend_mode)
  - [`soft_light`](https://en.wikipedia.org/wiki/Blend_modes#Soft_Light)
  - [`lighten_only`](https://en.wikipedia.org/wiki/Blend_modes#Lighten_Only)
  - [`screen`](https://en.wikipedia.org/wiki/Blend_modes#Screen)
  - [`dodge`](https://en.wikipedia.org/wiki/Blend_modes#Dodge_and_burn)
  - [`addition`](https://en.wikipedia.org/wiki/Blend_modes#Addition)
  - [`darken_only`](https://en.wikipedia.org/wiki/Blend_modes#Darken_Only)
  - [`multiply`](https://en.wikipedia.org/wiki/Blend_modes#Multiply)
  - [`hard_light`](https://en.wikipedia.org/wiki/Blend_modes#Hard_Light)
  - [`difference`](https://en.wikipedia.org/wiki/Blend_modes#Difference)
  - [`subtract`](https://en.wikipedia.org/wiki/Blend_modes#Subtract)
  - `grain_extract` (known from GIMP)
  - `grain_merge` (known from GIMP)
  - [`divide`](https://en.wikipedia.org/wiki/Blend_modes#Divide)
  - [`overlay`](https://en.wikipedia.org/wiki/Blend_modes#Overlay)
- Additional blend modes
  - RGB channel order only:
    - HSV/HSL modes:
      - `hsv_hue`
      - `hsv_saturation`
      - `hsv_value`
      - `hsl_color`
      - For more information about HSV/HSL, see https://en.wikipedia.org/wiki/HSL_and_HSV
    - LCh modes:
      - `lch_hue`
      - `lch_chroma`
      - `lch_color`
      - `lch_lightness`
      - For more information about CIELAB/LCh, see https://en.wikipedia.org/wiki/CIELAB_color_space
        - Note: due to how the color space works, these paths are relatively slow.
  - `exclusion`
  - [`burn`](https://en.wikipedia.org/wiki/Blend_modes#Dodge_and_burn)
  - [`linear_burn`](https://en.wikipedia.org/wiki/Blend_modes#Dodge_and_burn)
  - [`vivid_light`](https://en.wikipedia.org/wiki/Blend_modes#Dodge_and_burn)
  - `pin_light`

Channel-wise modes also work with BGR data if both inputs use BGR. Do not mix RGB and BGR inputs. The HSV/HSL and LCh modes require RGB channel ordering.

You can force a kernel by passing a string (or `KernelKind` value):

```python
out = sbm.screen(background, foreground, 0.5, "avx2")
```

## Tests

Correctness and performance:

```bash
python3 -m unittest discover tests/
```

Performance:

```bash
python3 -m unittest tests.test_performance
```

The performance test prints a markdown table of per-kernel speedups vs the NumPy reference
for common square sizes and screen resolutions.

## ARM

ARM isn't properly supported as I do not have a new enough ARM CPU to test on. 
Nor do I wish to use a cloud VM to test it. So, if you want ARM support, open a PR.
It should build and be faster, but there's no SIMD support there (yet).

ARM builds run in scalar-only mode (x86 SIMD is compile-time gated). To test ARM under Docker,
enable emulation and then build with the ARM platform. 

If you don't already have buildx/binfmt configured, run:

```bash
docker run --privileged --rm tonistiigi/binfmt --install arm64
```

Then build or run the ARM container:

```bash
docker compose up --build
```

This is incredibly slow. I wouldn't actually do this, but it's here.

## Notes

- SIMD kernels are selected at runtime: AVX2 → SSE4.2 → scalar.
- ARM builds are supported in scalar-only mode; x86 SIMD is compile-time gated. CI does not emit
  ARM artifacts.
- Reference tests adapted from the original project live in `tests/reference_blend_modes_tests.py`
  and are skipped unless the `blend_modes` package and test assets are available.
- The SIMD paths currently assume contiguous arrays (the input validation enforces this).

## Performance

The summary averages timings across the benchmark cases for each blend mode and kernel.
See the [full benchmark results](BENCHMARKS.md) for timings by image size, input dtype,
channel count, and opacity.

<!--
Set WRITE_RESULTS_TO_MARKDOWN in tests/test_performance.py to control whether the performance
test refreshes this summary and BENCHMARKS.md.
-->

<!-- PERF_RESULTS_START -->
| Mode           | Kernel | Ref (s)  | Kernel (s) | Speedup | Percent Change |
| -------------- | ------ | -------- | ---------- | ------- | -------------- |
| normal         | scalar | 0.176676 | 0.035423   | 4.99x   | -79.95%        |
| normal         | sse42  | 0.176676 | 0.010588   | 16.69x  | -94.01%        |
| normal         | avx2   | 0.176676 | 0.009821   | 17.99x  | -94.44%        |
| soft_light     | scalar | 0.248892 | 0.038435   | 6.48x   | -84.56%        |
| soft_light     | sse42  | 0.248892 | 0.011631   | 21.40x  | -95.33%        |
| soft_light     | avx2   | 0.248892 | 0.010584   | 23.52x  | -95.75%        |
| lighten_only   | scalar | 0.178252 | 0.038645   | 4.61x   | -78.32%        |
| lighten_only   | sse42  | 0.178252 | 0.010913   | 16.33x  | -93.88%        |
| lighten_only   | avx2   | 0.178252 | 0.009799   | 18.19x  | -94.50%        |
| screen         | scalar | 0.190203 | 0.035517   | 5.36x   | -81.33%        |
| screen         | sse42  | 0.190203 | 0.011416   | 16.66x  | -94.00%        |
| screen         | avx2   | 0.190203 | 0.010271   | 18.52x  | -94.60%        |
| dodge          | scalar | 0.189918 | 0.085599   | 2.22x   | -54.93%        |
| dodge          | sse42  | 0.189918 | 0.011563   | 16.42x  | -93.91%        |
| dodge          | avx2   | 0.189918 | 0.010187   | 18.64x  | -94.64%        |
| addition       | scalar | 0.180509 | 0.056154   | 3.21x   | -68.89%        |
| addition       | sse42  | 0.180509 | 0.011666   | 15.47x  | -93.54%        |
| addition       | avx2   | 0.180509 | 0.010022   | 18.01x  | -94.45%        |
| darken_only    | scalar | 0.173564 | 0.039738   | 4.37x   | -77.10%        |
| darken_only    | sse42  | 0.173564 | 0.010779   | 16.10x  | -93.79%        |
| darken_only    | avx2   | 0.173564 | 0.009775   | 17.76x  | -94.37%        |
| multiply       | scalar | 0.178455 | 0.034184   | 5.22x   | -80.84%        |
| multiply       | sse42  | 0.178455 | 0.010839   | 16.46x  | -93.93%        |
| multiply       | avx2   | 0.178455 | 0.009829   | 18.16x  | -94.49%        |
| hard_light     | scalar | 0.264934 | 0.071472   | 3.71x   | -73.02%        |
| hard_light     | sse42  | 0.264934 | 0.011860   | 22.34x  | -95.52%        |
| hard_light     | avx2   | 0.264934 | 0.010448   | 25.36x  | -96.06%        |
| difference     | scalar | 0.237586 | 0.034258   | 6.94x   | -85.58%        |
| difference     | sse42  | 0.237586 | 0.010876   | 21.85x  | -95.42%        |
| difference     | avx2   | 0.237586 | 0.009760   | 24.34x  | -95.89%        |
| subtract       | scalar | 0.180947 | 0.034613   | 5.23x   | -80.87%        |
| subtract       | sse42  | 0.180947 | 0.011642   | 15.54x  | -93.57%        |
| subtract       | avx2   | 0.180947 | 0.010317   | 17.54x  | -94.30%        |
| grain_extract  | scalar | 0.188896 | 0.057420   | 3.29x   | -69.60%        |
| grain_extract  | sse42  | 0.188896 | 0.011448   | 16.50x  | -93.94%        |
| grain_extract  | avx2   | 0.188896 | 0.010406   | 18.15x  | -94.49%        |
| grain_merge    | scalar | 0.185083 | 0.058764   | 3.15x   | -68.25%        |
| grain_merge    | sse42  | 0.185083 | 0.011361   | 16.29x  | -93.86%        |
| grain_merge    | avx2   | 0.185083 | 0.010075   | 18.37x  | -94.56%        |
| divide         | scalar | 0.189833 | 0.087222   | 2.18x   | -54.05%        |
| divide         | sse42  | 0.189833 | 0.011319   | 16.77x  | -94.04%        |
| divide         | avx2   | 0.189833 | 0.010295   | 18.44x  | -94.58%        |
| overlay        | scalar | 0.253026 | 0.070727   | 3.58x   | -72.05%        |
| overlay        | sse42  | 0.253026 | 0.011996   | 21.09x  | -95.26%        |
| overlay        | avx2   | 0.253026 | 0.010322   | 24.51x  | -95.92%        |
| hsv_hue        | scalar | 1.115674 | 0.155695   | 7.17x   | -86.04%        |
| hsv_hue        | sse42  | 1.115674 | 0.023530   | 47.41x  | -97.89%        |
| hsv_hue        | avx2   | 1.115674 | 0.016249   | 68.66x  | -98.54%        |
| hsv_saturation | scalar | 1.087278 | 0.123947   | 8.77x   | -88.60%        |
| hsv_saturation | sse42  | 1.087278 | 0.019991   | 54.39x  | -98.16%        |
| hsv_saturation | avx2   | 1.087278 | 0.014440   | 75.30x  | -98.67%        |
| hsv_value      | scalar | 1.082386 | 0.124478   | 8.70x   | -88.50%        |
| hsv_value      | sse42  | 1.082386 | 0.020337   | 53.22x  | -98.12%        |
| hsv_value      | avx2   | 1.082386 | 0.014665   | 73.81x  | -98.65%        |
| hsl_color      | scalar | 1.511053 | 0.139234   | 10.85x  | -90.79%        |
| hsl_color      | sse42  | 1.511053 | 0.021227   | 71.19x  | -98.60%        |
| hsl_color      | avx2   | 1.511053 | 0.015218   | 99.29x  | -98.99%        |
| lch_hue        | scalar | 1.382575 | 0.500890   | 2.76x   | -63.77%        |
| lch_hue        | sse42  | 1.382575 | 0.081434   | 16.98x  | -94.11%        |
| lch_hue        | avx2   | 1.382575 | 0.051918   | 26.63x  | -96.24%        |
| lch_chroma     | scalar | 1.354285 | 0.495393   | 2.73x   | -63.42%        |
| lch_chroma     | sse42  | 1.354285 | 0.082005   | 16.51x  | -93.94%        |
| lch_chroma     | avx2   | 1.354285 | 0.052457   | 25.82x  | -96.13%        |
| lch_color      | scalar | 1.394130 | 0.481890   | 2.89x   | -65.43%        |
| lch_color      | sse42  | 1.394130 | 0.068515   | 20.35x  | -95.09%        |
| lch_color      | avx2   | 1.394130 | 0.043102   | 32.35x  | -96.91%        |
| lch_lightness  | scalar | 1.370555 | 0.470907   | 2.91x   | -65.64%        |
| lch_lightness  | sse42  | 1.370555 | 0.068057   | 20.14x  | -95.03%        |
| lch_lightness  | avx2   | 1.370555 | 0.043941   | 31.19x  | -96.79%        |
| burn           | scalar | 0.288150 | 0.043115   | 6.68x   | -85.04%        |
| burn           | sse42  | 0.288150 | 0.011486   | 25.09x  | -96.01%        |
| burn           | avx2   | 0.288150 | 0.010255   | 28.10x  | -96.44%        |
| linear_burn    | scalar | 0.217579 | 0.040090   | 5.43x   | -81.57%        |
| linear_burn    | sse42  | 0.217579 | 0.011233   | 19.37x  | -94.84%        |
| linear_burn    | avx2   | 0.217579 | 0.010409   | 20.90x  | -95.22%        |
| exclusion      | scalar | 0.238299 | 0.035046   | 6.80x   | -85.29%        |
| exclusion      | sse42  | 0.238299 | 0.011028   | 21.61x  | -95.37%        |
| exclusion      | avx2   | 0.238299 | 0.010077   | 23.65x  | -95.77%        |
| vivid_light    | scalar | 0.389970 | 0.081450   | 4.79x   | -79.11%        |
| vivid_light    | sse42  | 0.389970 | 0.013148   | 29.66x  | -96.63%        |
| vivid_light    | avx2   | 0.389970 | 0.010770   | 36.21x  | -97.24%        |
| pin_light      | scalar | 0.286471 | 0.076585   | 3.74x   | -73.27%        |
| pin_light      | sse42  | 0.286471 | 0.011263   | 25.44x  | -96.07%        |
| pin_light      | avx2   | 0.286471 | 0.010267   | 27.90x  | -96.42%        |
<!-- PERF_RESULTS_END -->
