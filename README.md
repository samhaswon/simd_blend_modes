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
| normal         | scalar | 0.155875 | 0.033485   | 4.66x   | -78.52%        |
| normal         | sse42  | 0.155875 | 0.009333   | 16.70x  | -94.01%        |
| normal         | avx2   | 0.155875 | 0.008716   | 17.88x  | -94.41%        |
| soft_light     | scalar | 0.211735 | 0.035440   | 5.97x   | -83.26%        |
| soft_light     | sse42  | 0.211735 | 0.010470   | 20.22x  | -95.06%        |
| soft_light     | avx2   | 0.211735 | 0.009284   | 22.81x  | -95.62%        |
| lighten_only   | scalar | 0.155205 | 0.036551   | 4.25x   | -76.45%        |
| lighten_only   | sse42  | 0.155205 | 0.010093   | 15.38x  | -93.50%        |
| lighten_only   | avx2   | 0.155205 | 0.009088   | 17.08x  | -94.14%        |
| screen         | scalar | 0.164747 | 0.033720   | 4.89x   | -79.53%        |
| screen         | sse42  | 0.164747 | 0.010247   | 16.08x  | -93.78%        |
| screen         | avx2   | 0.164747 | 0.009170   | 17.97x  | -94.43%        |
| dodge          | scalar | 0.165248 | 0.083572   | 1.98x   | -49.43%        |
| dodge          | sse42  | 0.165248 | 0.010764   | 15.35x  | -93.49%        |
| dodge          | avx2   | 0.165248 | 0.009363   | 17.65x  | -94.33%        |
| addition       | scalar | 0.159226 | 0.054630   | 2.91x   | -65.69%        |
| addition       | sse42  | 0.159226 | 0.010615   | 15.00x  | -93.33%        |
| addition       | avx2   | 0.159226 | 0.009314   | 17.10x  | -94.15%        |
| darken_only    | scalar | 0.155956 | 0.037214   | 4.19x   | -76.14%        |
| darken_only    | sse42  | 0.155956 | 0.010070   | 15.49x  | -93.54%        |
| darken_only    | avx2   | 0.155956 | 0.009008   | 17.31x  | -94.22%        |
| multiply       | scalar | 0.159718 | 0.032610   | 4.90x   | -79.58%        |
| multiply       | sse42  | 0.159718 | 0.010125   | 15.77x  | -93.66%        |
| multiply       | avx2   | 0.159718 | 0.009021   | 17.71x  | -94.35%        |
| hard_light     | scalar | 0.235913 | 0.069619   | 3.39x   | -70.49%        |
| hard_light     | sse42  | 0.235913 | 0.010958   | 21.53x  | -95.36%        |
| hard_light     | avx2   | 0.235913 | 0.009491   | 24.86x  | -95.98%        |
| difference     | scalar | 0.216656 | 0.032474   | 6.67x   | -85.01%        |
| difference     | sse42  | 0.216656 | 0.010077   | 21.50x  | -95.35%        |
| difference     | avx2   | 0.216656 | 0.009007   | 24.05x  | -95.84%        |
| subtract       | scalar | 0.159100 | 0.031677   | 5.02x   | -80.09%        |
| subtract       | sse42  | 0.159100 | 0.010532   | 15.11x  | -93.38%        |
| subtract       | avx2   | 0.159100 | 0.009301   | 17.10x  | -94.15%        |
| grain_extract  | scalar | 0.163124 | 0.055536   | 2.94x   | -65.95%        |
| grain_extract  | sse42  | 0.163124 | 0.010204   | 15.99x  | -93.74%        |
| grain_extract  | avx2   | 0.163124 | 0.009152   | 17.82x  | -94.39%        |
| grain_merge    | scalar | 0.163439 | 0.055701   | 2.93x   | -65.92%        |
| grain_merge    | sse42  | 0.163439 | 0.010219   | 15.99x  | -93.75%        |
| grain_merge    | avx2   | 0.163439 | 0.009157   | 17.85x  | -94.40%        |
| divide         | scalar | 0.166393 | 0.085078   | 1.96x   | -48.87%        |
| divide         | sse42  | 0.166393 | 0.010350   | 16.08x  | -93.78%        |
| divide         | avx2   | 0.166393 | 0.009196   | 18.09x  | -94.47%        |
| overlay        | scalar | 0.219259 | 0.068386   | 3.21x   | -68.81%        |
| overlay        | sse42  | 0.219259 | 0.010560   | 20.76x  | -95.18%        |
| overlay        | avx2   | 0.219259 | 0.009344   | 23.46x  | -95.74%        |
| hsv_hue        | scalar | 1.014755 | 0.150262   | 6.75x   | -85.19%        |
| hsv_hue        | sse42  | 1.014755 | 0.022653   | 44.80x  | -97.77%        |
| hsv_hue        | avx2   | 1.014755 | 0.015426   | 65.78x  | -98.48%        |
| hsv_saturation | scalar | 1.003585 | 0.119311   | 8.41x   | -88.11%        |
| hsv_saturation | sse42  | 1.003585 | 0.019539   | 51.36x  | -98.05%        |
| hsv_saturation | avx2   | 1.003585 | 0.014092   | 71.22x  | -98.60%        |
| hsv_value      | scalar | 1.004906 | 0.119384   | 8.42x   | -88.12%        |
| hsv_value      | sse42  | 1.004906 | 0.019603   | 51.26x  | -98.05%        |
| hsv_value      | avx2   | 1.004906 | 0.013994   | 71.81x  | -98.61%        |
| hsl_color      | scalar | 1.425220 | 0.135775   | 10.50x  | -90.47%        |
| hsl_color      | sse42  | 1.425220 | 0.020555   | 69.34x  | -98.56%        |
| hsl_color      | avx2   | 1.425220 | 0.014556   | 97.91x  | -98.98%        |
| lch_hue        | scalar | 1.247814 | 0.484427   | 2.58x   | -61.18%        |
| lch_hue        | sse42  | 1.247814 | 0.289254   | 4.31x   | -76.82%        |
| lch_hue        | avx2   | 1.247814 | 0.275633   | 4.53x   | -77.91%        |
| lch_chroma     | scalar | 1.234542 | 0.478998   | 2.58x   | -61.20%        |
| lch_chroma     | sse42  | 1.234542 | 0.286600   | 4.31x   | -76.78%        |
| lch_chroma     | avx2   | 1.234542 | 0.273326   | 4.52x   | -77.86%        |
| lch_color      | scalar | 1.246122 | 0.454374   | 2.74x   | -63.54%        |
| lch_color      | sse42  | 1.246122 | 0.281942   | 4.42x   | -77.37%        |
| lch_color      | avx2   | 1.246122 | 0.272545   | 4.57x   | -78.13%        |
| lch_lightness  | scalar | 1.247123 | 0.449972   | 2.77x   | -63.92%        |
| lch_lightness  | sse42  | 1.247123 | 0.281101   | 4.44x   | -77.46%        |
| lch_lightness  | avx2   | 1.247123 | 0.269027   | 4.64x   | -78.43%        |
| burn           | scalar | 0.253980 | 0.041142   | 6.17x   | -83.80%        |
| burn           | sse42  | 0.253980 | 0.010856   | 23.40x  | -95.73%        |
| burn           | avx2   | 0.253980 | 0.009430   | 26.93x  | -96.29%        |
| linear_burn    | scalar | 0.192321 | 0.037984   | 5.06x   | -80.25%        |
| linear_burn    | sse42  | 0.192321 | 0.010168   | 18.91x  | -94.71%        |
| linear_burn    | avx2   | 0.192321 | 0.009117   | 21.10x  | -95.26%        |
| exclusion      | scalar | 0.209500 | 0.033097   | 6.33x   | -84.20%        |
| exclusion      | sse42  | 0.209500 | 0.010319   | 20.30x  | -95.07%        |
| exclusion      | avx2   | 0.209500 | 0.009178   | 22.83x  | -95.62%        |
| vivid_light    | scalar | 0.350478 | 0.079250   | 4.42x   | -77.39%        |
| vivid_light    | sse42  | 0.350478 | 0.012354   | 28.37x  | -96.48%        |
| vivid_light    | avx2   | 0.350478 | 0.010159   | 34.50x  | -97.10%        |
| pin_light      | scalar | 0.254989 | 0.072711   | 3.51x   | -71.48%        |
| pin_light      | sse42  | 0.254989 | 0.010640   | 23.96x  | -95.83%        |
| pin_light      | avx2   | 0.254989 | 0.009389   | 27.16x  | -96.32%        |
<!-- PERF_RESULTS_END -->
