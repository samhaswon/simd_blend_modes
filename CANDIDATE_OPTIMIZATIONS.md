# Candidate optimizations for SIMD LCh image blending

## Scope

Optimize the sRGB → linear RGB → XYZ → CIELAB → LCh → blend → CIELAB → XYZ → linear RGB → sRGB pipeline for binary32 SIMD. Assume finite image inputs, normalized sRGB, and radians for hue. Target ISA, gamut policy, hue interpolation semantics, and acceptable error remain to be specified. Examples are scalar C expressions intended for translation to vector operations, not production-ready libm replacements.

## 1. Candidate inventory

| Operation | Candidates | Main trade-off |
|---|---|---|
| sRGB decoding | LUT, Chebyshev, minimax polynomial | Gather cost versus FMA count |
| sRGB encoding | Transformed-domain polynomial, piecewise polynomial, LUT | Square-root latency versus approximation error |
| `frexpf` | Exponent extraction, arithmetic normalization | IEEE representation dependence |
| `ldexpf` | Exponent adjustment, power-of-two scaling | Boundary and rounding handling |
| `cbrtf` | Bit seed + Newton/Halley, minimax, LUT, rational approximation | Division cost versus polynomial degree |
| `hypotf` | Square root of sum of squares | Requires bounded inputs |
| `atan2f` | Octant reduction + odd polynomial | Division and quadrant masks |
| `sinf`, `cosf` | Shared range reduction + polynomials | Angle range contract |
| Hue representation | Unit vectors, direct chroma scaling | Interpolation semantics and neutral colors |
| Matrix transforms | Precombined coefficients, FMA | Floating-point reassociation |
| Data layout | SoA, AoSoA, fused stages | Conversion overhead and register pressure |

## 2. sRGB transfer functions

Retain the standard piecewise transfer functions and use comparison masks and selection rather than per-lane branches. For decoding, the nonlinear domain is [0.04045, 1]. For encoding, clamp to [0, 1] as in the original Python implementation and approximate the nonlinear domain [0.0031308, 1].

### 2.1 Decode: cubic baseline

```c
static inline float srgb_decode_cubic(float x)
{
    return x * (x * (x * 0.305306011f + 0.682171111f) + 0.012522878f);
}
```

This inexpensive Ian Taylor approximation does not preserve the linear toe and can introduce significant relative error in dark colors. Treat it as a throughput baseline, not the preferred Lab conversion.

### 2.2 Decode: piecewise degree-six polynomial

```c
static inline float srgb_decode(float x)
{
    float p = -0.055660896f;
    p = p * x + 0.237139195f;
    p = p * x - 0.457558572f;
    p = p * x + 0.737174809f;
    p = p * x + 0.503771663f;
    p = p * x + 0.0342606977f;
    p = p * x + 0.000873099605f;
    return x <= 0.04045f ? x * (1.0f / 12.92f) : p;
}
```

### 2.3 Encode: fourth-root domain transformation

Let `t = sqrt(sqrt(x))`. Then `x^(1/2.4) = t^(5/3)`. Approximate the complete nonlinear encoding function in this transformed domain.

```c
static inline float srgb_encode(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    float t = sqrtf(sqrtf(x));
    float p = -0.0681565404f;
    p = p * t + 0.294522047f;
    p = p * t - 0.589884520f;
    p = p * t + 1.26617742f;
    p = p * t + 0.158231959f;
    p = p * t - 0.0608903803f;
    return x <= 0.0031308f ? x * 12.92f : p;
}
```

Compare against direct piecewise minimax polynomials, rational minimax approximations, and square-root-based approximations. For 8-bit input, a 256-entry decode LUT is also a strong candidate; benchmark gather or shuffle-based implementations. Encoding LUTs require interpolation or quantization and a separate error budget.

## 3. XYZ and Lab

Fold reference-white normalization into the RGB-to-XYZ matrix and its inverse where applicable. Preserve the chosen white point and chromatic adaptation. Use FMAs for matrix evaluation.

The Lab forward helper is `cbrt(t)` above epsilon = 216/24389, and `(841/108)*t + 4/29` otherwise. Its inverse is cubic above 6/29 and linear otherwise.

### 3.1 Cube-root bit seed with Newton refinement

```c
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline float lab_f(float x)
{
    const float epsilon = 216.0f / 24389.0f;
    float v = fmaxf(x, epsilon);
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    bits = bits / 3U + 0x2a5137a0U;
    float y;
    memcpy(&y, &bits, sizeof(y));
    y = (2.0f * y + v / (y * y)) * (1.0f / 3.0f);
    y = (2.0f * y + v / (y * y)) * (1.0f / 3.0f);
    return x > epsilon ? y : x * (841.0f / 108.0f) + 4.0f / 29.0f;
}

static inline float lab_f_inverse(float x)
{
    return x > 6.0f / 29.0f
        ? x * x * x
        : (108.0f / 841.0f) * (x - 4.0f / 29.0f);
}
```

Requires IEEE 754 binary32 with compatible integer representation. SIMD bit casts replace `memcpy`; integer division by three may require widening multiplication and shifts. Benchmark reciprocal estimates with refinement against vector division. Clamp inactive lanes before evaluating the root. Verify actual normalized XYZ range rather than assuming it never exceeds one.

### 3.2 Alternative root methods

- Newton: `y = (2*y + x/(y*y))/3`, quadratic local convergence.
- Halley: `y = y*(y*y*y + 2*x)/(2*y*y*y + x)`, cubic local convergence.
- Chebyshev or Remez minimax polynomial, preferably with relative-error objective for roots.
- Piecewise polynomial or LUT seed followed by refinement.
- Rational minimax or Padé approximation; division may offset lower degree.
- Higher-order Householder, bisection, or digit-by-digit extraction as secondary candidates; generally less attractive for floating-point SIMD.

Range reduction avoids intermediate overflow and underflow for general-purpose roots.

### 3.3 `frexpf` and `ldexpf` alternatives

These are exact binary scaling operations for representable results, not transcendental approximations. For positive or negative normal binary32 input, with `bits` the bit representation:

```c
*exp = (int)((bits >> 23) & 0xffU) - 126;
bits = (bits & 0x807fffffU) | 0x3f000000U;
```

For `ldexpf`, construct a normal power-of-two scale for exponents -126 through 127:

```c
uint32_t bits = (uint32_t)(exp + 127) << 23;
float scale;
memcpy(&scale, &bits, sizeof(scale));
return x * scale;
```

General implementations must handle signed zero, subnormals, infinities, NaNs, overflow, underflow and rounding. Chunked scaling, arithmetic normalization and ISA-specific exponent instructions are alternatives. Avoid intermediate underflow or overflow. AVX-512 exponent/mantissa and scaling instructions may be useful where available.

For a range-reduced cube root, decompose `x = m*2^e`, with `m` in [0.5,1), and `e = 3*q+r`, with `r` in {0,1,2}. Then `cbrt(x) = cbrt(m)*2^(r/3)*2^q`. Correct C's negative remainder before indexing the three reconstruction constants. This is optional for the bounded Lab helper.

## 4. Lab to LCh

### 4.1 Chroma

```c
float chroma = sqrtf(a * a + b * b);
```

This is appropriate for bounded Lab values; it is not a general overflow-safe `hypotf` replacement. FMA and reciprocal square root are candidates where appropriate.

### 4.2 Hue: octant-reduced atan2

```c
static inline float fast_atan2(float y, float x)
{
    const float pi = 3.14159265358979323846f;
    const float half_pi = 1.57079632679489661923f;
    float ax = fabsf(x);
    float ay = fabsf(y);
    float hi = fmaxf(ax, ay);
    float lo = fminf(ax, ay);
    float z = lo / (hi == 0.0f ? 1.0f : hi);
    float z2 = z * z;
    float p = 0.0208351f;
    p = p * z2 - 0.0851330f;
    p = p * z2 + 0.1801410f;
    p = p * z2 - 0.3302995f;
    p = p * z2 + 0.9998660f;
    p *= z;
    p = ay > ax ? half_pi - p : p;
    p = x < 0.0f ? pi - p : p;
    return copysignf(p, y);
}
```

Use vector min/max, masks, reciprocal/division and sign-bit operations. This is not a full IEEE `atan2f` replacement. In particular, signed zero and nonfinite semantics differ. Define an explicit neutral-color policy.

## 5. LCh to Lab: combined sine and cosine

For bounded hue, reduce to [-pi/4, pi/4] by subtracting the nearest multiple of pi/2. Evaluate odd sine and even cosine polynomials with shared squared argument, then reconstruct via quadrant masks, swaps and sign changes. Multiply both results by chroma. Use minimax coefficients or a vector library; coefficients and reduction accuracy need separate validation. Large-argument libm reduction is unnecessary only if the angle range contract is enforced.

## 6. Eliminate hue angles when possible

Represent hue as a unit vector `(u,v) = (a,b)/C` instead of a scalar angle. Reconstruct Lab with `(a,b) = C*(u,v)`. This removes all trig for hue selection, chroma scaling and independent lightness changes.

For transferring source hue onto destination chroma:

```c
float src_c2 = src_a * src_a + src_b * src_b;
float dst_c2 = dst_a * dst_a + dst_b * dst_b;
float scale = sqrtf(dst_c2 / (src_c2 > 0.0f ? src_c2 : 1.0f));
float out_a = src_a * scale;
float out_b = src_b * scale;
```

The example returns neutral when source chroma is zero; that is a policy choice, not necessarily the intended blend behavior. Consider retaining destination hue or borrowing a defined hue instead. Near-zero chroma may require a threshold.

### 6.1 Interpolation candidates

- Angular interpolation: preserve the specified hue wrapping and arc selection. For shortest-arc interpolation, compute relative angle with `atan2(cross(u0,u1), dot(u0,u1))`, multiply by blend factor, then rotate `u0` using combined sine/cosine. Define the antipodal tie policy.
- NLERP: normalize `(1-t)*u0 + t*u1`. Avoids trig, but does not preserve constant angular velocity and degenerates for opposing hues at the midpoint. Use only if changed semantics are acceptable.
- Cartesian Lab interpolation: no hue conversion at all, but changes both chroma and hue trajectories relative to LCh interpolation.

## 7. SIMD implementation considerations

- Use SoA or AoSoA where practical; benchmark packed RGB/RGBA deinterleaving and reinterleaving.
- Fuse conversion and blending stages to reduce intermediate memory traffic; watch register pressure and spills.
- Use masks for piecewise transfer functions, quadrant selection and neutral handling. Ensure inactive lanes do not cause invalid arithmetic on ISAs that evaluate both branches.
- Compare Horner (low operation count) with Estrin (shorter dependency chains).
- Generate coefficients offline using Sollya/Remez or NumPy Chebyshev fitting; evaluate reference functions with MPFR or high precision. Chebyshev fitting is not necessarily minimax.
- Compare exact division/sqrt with reciprocal/rsqrt estimates and Newton refinement. ISA and microarchitecture determine the trade-off.
- Prefer selective compiler floating-point flags and inspect assembly; blanket fast-math may alter NaN, signed-zero, reassociation and rounding semantics.
- Preserve alpha handling, premultiplication conventions, gamut clipping and tail handling. Do not move clipping across nonlinear transforms without validating semantics.

## 8. Validation and benchmark plan

1. Establish a double-precision reference implementing the same color space, white point, gamut and hue policies as the Python code.
2. Measure maximum absolute/relative error for each approximation; measure ULP where relevant. Check endpoints, monotonicity, continuity and FMA versus non-FMA evaluation.
3. Test all 256 decode inputs for 8-bit images; sample float domains densely, especially transfer-function thresholds and Lab epsilon.
4. Test black, white, near-neutral colors, saturated primaries, out-of-gamut intermediates, hue wraparound and antipodal hues.
5. Measure end-to-end RGB round-trip error, output code-value differences and CIEDE2000. Compare blend outputs, not just isolated conversions.
6. Benchmark scalar libm, compiler vector math, SLEEF, and specialized kernels on representative images. Report cycles/pixel, throughput, compiler flags, ISA, CPU, and memory layout. Inspect generated assembly.
7. Set acceptable numerical and perceptual error thresholds before selecting the fastest candidate.

## 9. Suggested evaluation order

1. Eliminate unnecessary hue conversion where blend semantics permit.
2. Establish a vector-library baseline with SLEEF.
3. Replace hypot with bounded sqrt and fuse matrices.
4. Compare decode LUT and polynomial; compare encode transformed polynomial and direct piecewise minimax.
5. Compare cube-root seed/refinement against vector cbrt and polynomial candidates.
6. If angular interpolation is required, benchmark reduced atan2 and shared sincos.
7. Tune layout, FMA scheduling and reciprocal refinements on the actual target ISA.

## References and limitations

- [SLEEF vector math library](https://github.com/shibatch/sleef)
- [Ian Taylor: sRGB approximations](https://chilliant.blogspot.com/2012/08/srgb-approximations-for-hlsl.html)
- [Sollya](https://www.sollya.org/)
- [CSS Color 4: color conversion reference code](https://www.w3.org/TR/css-color-4/#color-conversion-code)

The coefficients are carried forward from the preceding discussion. They are candidates, not certified minimax or correctly rounded implementations. No target-specific performance measurements, exhaustive error bounds, or cumulative perceptual-error measurements have been established. The scalar snippets assume finite inputs and require appropriate headers and ISA-specific adaptation.

Fresh numerical spot-check: 500,001 float32 samples per nonlinear interval, non-fused Horner evaluation versus float64 reference, yielded maximum absolute errors of 2.258e-05 for decoding and 2.538e-05 for encoding. These are sampled errors, not bounds.
