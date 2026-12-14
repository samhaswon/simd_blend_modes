#ifndef SIMD_BLEND_MODES_BLEND_COMMON_H
#define SIMD_BLEND_MODES_BLEND_COMMON_H

#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #define SIMD_BLEND_MODES_X86 1
#else
  #define SIMD_BLEND_MODES_X86 0
#endif

#if SIMD_BLEND_MODES_X86
  #include <smmintrin.h>
  #include <tmmintrin.h>
  #include <immintrin.h>
#endif

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL SIMD_BLEND_MODES_ARRAY_API
#include <numpy/arrayobject.h>

/* Specialize the shared loops at each caller so the compiler can see the mode
 * callbacks and keep pixel vectors live across the blend arithmetic. */
#if SIMD_BLEND_MODES_X86 && defined(_MSC_VER)
  #define SIMD_BLEND_MODES_SPECIALIZE static __forceinline
#elif SIMD_BLEND_MODES_X86 && (defined(__GNUC__) || defined(__clang__))
  #define SIMD_BLEND_MODES_SPECIALIZE static inline __attribute__((always_inline))
#else
  #define SIMD_BLEND_MODES_SPECIALIZE static inline
#endif

/* ----- Runtime CPU feature detection (GCC/Clang + MSVC) ----- */
#if SIMD_BLEND_MODES_X86
  #if defined(_MSC_VER)
    #include <intrin.h>
    static int os_supports_avx(void) {
        /* Check OSXSAVE + XCR0[2:1] == 11b so OS saves YMM state */
        int cpuInfo[4];
        __cpuid(cpuInfo, 1);
        int ecx = cpuInfo[2];
        int osxsave = (ecx >> 27) & 1;
        if (!osxsave) return 0;
        unsigned long long xcr0 = _xgetbv(0);
        return ((xcr0 & 0x6) == 0x6); /* XMM (bit1) and YMM (bit2) state enabled */
    }

    static int cpu_supports_avx2(void) {
        int cpuInfo[4];
        __cpuid(cpuInfo, 1);
        int ecx = cpuInfo[2];
        int avx   = (ecx >> 28) & 1;
        int osxsave = (ecx >> 27) & 1;
        if (!(avx && osxsave && os_supports_avx())) return 0;

        /* Leaf 7, subleaf 0: EBX bit 5 = AVX2 */
        int ex[4];
        __cpuidex(ex, 7, 0);
        int ebx = ex[1];
        return (ebx >> 5) & 1;
    }

    static int cpu_supports_sse42(void) {
        int cpuInfo[4];
        __cpuid(cpuInfo, 1);
        int ecx = cpuInfo[2];
        return (ecx >> 20) & 1; /* SSE4.2 */
    }
  #else
    /* GCC/Clang path */
    static int os_supports_avx(void) {
    #if defined(__GNUC__) || defined(__clang__)
        /* If we’re here, assume OS supports AVX when the CPU supports it.
           For full rigor you can also call xgetbv via inline asm, but it’s uncommon to lack it. */
        return 1;
    #else
        return 0;
    #endif
    }

    static int cpu_supports_avx2(void) {
    #if defined(__GNUC__) || defined(__clang__)
        /* Requires -mavx2 at compile, but we only *call* the AVX2 kernel if true. */
        return __builtin_cpu_supports("avx2");
    #else
        return 0;
    #endif
    }

    static int cpu_supports_sse42(void) {
    #if defined(__GNUC__) || defined(__clang__)
        return __builtin_cpu_supports("sse4.2");
    #else
        return 0;
    #endif
    }
  #endif
#else
  static int os_supports_avx(void) { return 0; }
  static int cpu_supports_avx2(void) { return 0; }
  static int cpu_supports_sse42(void) { return 0; }
#endif

typedef enum {
    KERNEL_AUTO = 0,
    KERNEL_SCALAR = 1,
    KERNEL_SSE42 = 2,  /* 128-bit vectors */
    KERNEL_AVX2 = 3  /* 256-bit vectors */
} kernel_kind;

/* ---------- Kernel dispatch ---------- */

static kernel_kind pick_kernel(const char *force_name) {
#if !SIMD_BLEND_MODES_X86
    (void)force_name;
    return KERNEL_SCALAR;
#endif
    if (force_name) {
        if (strcmp(force_name, "scalar") == 0) return KERNEL_SCALAR;
        if (strcmp(force_name, "sse42")  == 0) {
            return cpu_supports_sse42() ? KERNEL_SSE42 : KERNEL_SCALAR;
        }
        if (strcmp(force_name, "avx2")   == 0) {
            return (cpu_supports_avx2() && os_supports_avx()) ? KERNEL_AVX2 : KERNEL_SCALAR;
        }
        if (strcmp(force_name, "auto")   == 0) {/* fall through */}
    }
    /* Auto: prefer AVX2, then SSE4.2, else scalar */
    if (cpu_supports_avx2() && os_supports_avx()) return KERNEL_AVX2;
    if (cpu_supports_sse42()) return KERNEL_SSE42;
    return KERNEL_SCALAR;
}

typedef struct {
    PyArrayObject *array;
    int channels;
    int is_uint8;
    const uint8_t *u8;
    const float *f32;
} BlendArray;

typedef struct {
    PyArrayObject *array;
    int channels;
    int is_uint8;
    uint8_t *u8;
    float *f32;
} BlendOutput;

typedef float (*blend_comp_fn)(float in_c, float layer_c);

#if SIMD_BLEND_MODES_X86
typedef __m128 (*blend_comp_fn128)(__m128 in_c, __m128 layer_c);
typedef __m256 (*blend_comp_fn256)(__m256 in_c, __m256 layer_c);
typedef __m128 (*blend_comp_fn128_u8)(__m128i in_c, __m128i layer_c, __m128 inv255);
typedef __m256 (*blend_comp_fn256_u8)(__m256i in_c, __m256i layer_c, __m256 inv255);
#else
typedef void *blend_comp_fn128;
typedef void *blend_comp_fn256;
typedef void *blend_comp_fn128_u8;
typedef void *blend_comp_fn256_u8;
#endif

#if SIMD_BLEND_MODES_X86
#define SIMD_BLEND_MODES_SIMD_ARGS(comp_sse, comp_avx) (comp_sse), (comp_avx)
#define SIMD_BLEND_MODES_SIMD_U8_ARGS(comp_sse, comp_avx) (comp_sse), (comp_avx)
#else
#define SIMD_BLEND_MODES_SIMD_ARGS(comp_sse, comp_avx) NULL, NULL
#define SIMD_BLEND_MODES_SIMD_U8_ARGS(comp_sse, comp_avx) NULL, NULL
#endif

#if SIMD_BLEND_MODES_X86
#if defined(_MSC_VER)
  #define SIMD_BLEND_MODES_ALIGN16 __declspec(align(16))
#else
  #define SIMD_BLEND_MODES_ALIGN16 __attribute__((aligned(16)))
#endif

static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgba_r[16] = {
    0, 0x80, 0x80, 0x80, 4, 0x80, 0x80, 0x80,
    8, 0x80, 0x80, 0x80, 12, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgba_g[16] = {
    1, 0x80, 0x80, 0x80, 5, 0x80, 0x80, 0x80,
    9, 0x80, 0x80, 0x80, 13, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgba_b[16] = {
    2, 0x80, 0x80, 0x80, 6, 0x80, 0x80, 0x80,
    10, 0x80, 0x80, 0x80, 14, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgba_a[16] = {
    3, 0x80, 0x80, 0x80, 7, 0x80, 0x80, 0x80,
    11, 0x80, 0x80, 0x80, 15, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgb_r[16] = {
    0, 3, 6, 9, 0x80, 0x80, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgb_g[16] = {
    1, 4, 7, 10, 0x80, 0x80, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_rgb_b[16] = {
    2, 5, 8, 11, 0x80, 0x80, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_pack_rgb_r[16] = {
    0, 0x80, 0x80, 1,
    0x80, 0x80, 2, 0x80,
    0x80, 3, 0x80, 0x80,
    0x80, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_pack_rgb_g[16] = {
    0x80, 0, 0x80, 0x80,
    1, 0x80, 0x80, 2,
    0x80, 0x80, 3, 0x80,
    0x80, 0x80, 0x80, 0x80
};
static const SIMD_BLEND_MODES_ALIGN16 uint8_t k_mask_pack_rgb_b[16] = {
    0x80, 0x80, 0, 0x80,
    0x80, 1, 0x80, 0x80,
    2, 0x80, 0x80, 3,
    0x80, 0x80, 0x80, 0x80
};

static inline __m256 mul_add_ps256(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline __m256 fnmadd_ps256(__m256 a, __m256 b, __m256 c) {
#ifdef __FMA__
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

static inline __m128 u32_to_unit_f32_sse(__m128i v, __m128 inv255) {
    return _mm_mul_ps(_mm_cvtepi32_ps(v), inv255);
}

static inline __m256 u32_to_unit_f32_avx2(__m256i v, __m256 inv255) {
    return _mm256_mul_ps(_mm256_cvtepi32_ps(v), inv255);
}

/* Convert 8 consecutive u8 to float32 in [0,1] (for grayscale im_alpha). */
static inline __m256 load8_u8_to_unit_f32_avx2(const uint8_t *p, __m256 inv255) {
    __m128i v8  = _mm_loadl_epi64((const __m128i*)p);        /* 8 bytes -> XMM */
    __m256i v32 = _mm256_cvtepu8_epi32(v8);                  /* widen to 8 x u32 */
    return _mm256_mul_ps(_mm256_cvtepi32_ps(v32), inv255);
}

static inline void load_rgba8_u8_to_u32_avx2(const uint8_t *p,
                                             __m256i *r, __m256i *g,
                                             __m256i *b, __m256i *a) {
    // Each dword already holds one little-endian RGBA pixel.
    __m256i pixels = _mm256_loadu_si256((const __m256i *)p);
    __m256i mask = _mm256_set1_epi32(255);
    *r = _mm256_and_si256(pixels, mask);
    *g = _mm256_and_si256(_mm256_srli_epi32(pixels, 8), mask);
    *b = _mm256_and_si256(_mm256_srli_epi32(pixels, 16), mask);
    *a = _mm256_srli_epi32(pixels, 24);
}

static inline void load16_u8_to_unit_f32_avx2(const uint8_t *p, __m256 inv255,
                                              __m256 *lo, __m256 *hi) {
    __m128i v16 = _mm_loadu_si128((const __m128i*)p);        /* 16 bytes */
    __m256i v32_lo = _mm256_cvtepu8_epi32(v16);
    __m128i v8_hi = _mm_srli_si128(v16, 8);
    __m256i v32_hi = _mm256_cvtepu8_epi32(v8_hi);
    *lo = _mm256_mul_ps(_mm256_cvtepi32_ps(v32_lo), inv255);
    *hi = _mm256_mul_ps(_mm256_cvtepi32_ps(v32_hi), inv255);
}

static inline void load16_u8_to_unit_f32_avx2_from_xmm(__m128i v16, __m256 inv255,
                                                       __m256 *lo, __m256 *hi) {
    __m256i v32_lo = _mm256_cvtepu8_epi32(v16);
    __m128i v8_hi = _mm_srli_si128(v16, 8);
    __m256i v32_hi = _mm256_cvtepu8_epi32(v8_hi);
    *lo = _mm256_mul_ps(_mm256_cvtepi32_ps(v32_lo), inv255);
    *hi = _mm256_mul_ps(_mm256_cvtepi32_ps(v32_hi), inv255);
}

static inline __m256 clamp01_ps(__m256 x) {
    return _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(0.0f)), _mm256_set1_ps(1.0f));
}

static inline void load_rgba8_u8_to_unit_f32_avx2(const uint8_t *p, __m256 inv255,
                                                  __m256 *r, __m256 *g, __m256 *b,
                                                  __m256 *a) {
    __m256i ri, gi, bi, ai;
    load_rgba8_u8_to_u32_avx2(p, &ri, &gi, &bi, &ai);
    *r = u32_to_unit_f32_avx2(ri, inv255);
    *g = u32_to_unit_f32_avx2(gi, inv255);
    *b = u32_to_unit_f32_avx2(bi, inv255);
    *a = u32_to_unit_f32_avx2(ai, inv255);
}

/* Replace NaN with 0.0f (Inf is not expected from uint8-origin math). */
static inline __m256 nan_to_num_ps(__m256 x) {
    __m256 cmp = _mm256_cmp_ps(x, x, _CMP_ORD_Q); /* 0 for NaN lanes */
    return _mm256_blendv_ps(_mm256_set1_ps(0.0f), x, cmp);
}

/* Convert 4 float32 RGB vectors in [0,1] to uint8_t RGBRGBRGBRGB without branches. */
static inline __m128i pack_unit_f32_to_u8_rgb4(__m128 fr, __m128 fg, __m128 fb) {
    const __m128 scale = _mm_set1_ps(255.0f);
    const __m128i zero = _mm_setzero_si128();
    const __m128i max255 = _mm_set1_epi32(255);

    __m128i ir = _mm_cvttps_epi32(_mm_mul_ps(fr, scale));
    __m128i ig = _mm_cvttps_epi32(_mm_mul_ps(fg, scale));
    __m128i ib = _mm_cvttps_epi32(_mm_mul_ps(fb, scale));

    ir = _mm_min_epi32(_mm_max_epi32(ir, zero), max255);
    ig = _mm_min_epi32(_mm_max_epi32(ig, zero), max255);
    ib = _mm_min_epi32(_mm_max_epi32(ib, zero), max255);

    __m128i ir16 = _mm_packus_epi32(ir, zero);
    __m128i ig16 = _mm_packus_epi32(ig, zero);
    __m128i ib16 = _mm_packus_epi32(ib, zero);

    __m128i ir8 = _mm_packus_epi16(ir16, zero);
    __m128i ig8 = _mm_packus_epi16(ig16, zero);
    __m128i ib8 = _mm_packus_epi16(ib16, zero);

    const __m128i mask_r = _mm_load_si128((const __m128i *)k_mask_pack_rgb_r);
    const __m128i mask_g = _mm_load_si128((const __m128i *)k_mask_pack_rgb_g);
    const __m128i mask_b = _mm_load_si128((const __m128i *)k_mask_pack_rgb_b);

    __m128i packed = _mm_or_si128(
        _mm_or_si128(_mm_shuffle_epi8(ir8, mask_r),
                     _mm_shuffle_epi8(ig8, mask_g)),
        _mm_shuffle_epi8(ib8, mask_b));

    return packed;
}

static inline __m128i pack_unit_f32_to_u8_rgba4(__m128 fr, __m128 fg, __m128 fb, __m128 fa) {
    const __m128 scale = _mm_set1_ps(255.0f);
    __m128i r = _mm_cvtps_epi32(_mm_mul_ps(fr, scale));
    __m128i g = _mm_cvtps_epi32(_mm_mul_ps(fg, scale));
    __m128i b = _mm_cvtps_epi32(_mm_mul_ps(fb, scale));
    __m128i a = _mm_cvtps_epi32(_mm_mul_ps(fa, scale));

    // Signed saturation to 16 bits followed by unsigned byte saturation.
    __m128i rb = _mm_packs_epi32(r, b);
    __m128i ga = _mm_packs_epi32(g, a);
    __m128i rg = _mm_unpacklo_epi16(rb, ga);
    __m128i ba = _mm_unpackhi_epi16(rb, ga);
    __m128i bytes = _mm_packus_epi16(rg, ba);
    __m128i packed = _mm_unpacklo_epi16(bytes, _mm_srli_si128(bytes, 8));
    return packed;
}

static inline void store_unit_f32_to_u8_rgb4(__m128 fr, __m128 fg, __m128 fb,
                                             uint8_t *out_ptr) {
    __m128i packed = pack_unit_f32_to_u8_rgb4(fr, fg, fb);
    _mm_storel_epi64((__m128i*)out_ptr, packed);
    __m128i tail_vec = _mm_srli_si128(packed, 8);
    uint32_t tail = (uint32_t)_mm_cvtsi128_si32(tail_vec);
    memcpy(out_ptr + 8, &tail, sizeof(tail));
}
static inline void store_unit_f32_to_u8_rgb4_u16(__m128 fr, __m128 fg, __m128 fb,
                                                 uint8_t *out_ptr) {
    __m128i packed = pack_unit_f32_to_u8_rgb4(fr, fg, fb);
    _mm_storeu_si128((__m128i*)out_ptr, packed);
}

static inline void store_unit_f32_to_u8_rgba4(__m128 fr, __m128 fg, __m128 fb, __m128 fa,
                                              uint8_t *out_ptr) {
    __m128i packed = pack_unit_f32_to_u8_rgba4(fr, fg, fb, fa);
    _mm_storeu_si128((__m128i*)out_ptr, packed);
}

static inline void store_rgba4_u8(BlendOutput *output, npy_intp index,
                                  __m128 r, __m128 g, __m128 b, __m128 a) {
    uint8_t *out_ptr = output->u8 + (index * output->channels);
    store_unit_f32_to_u8_rgba4(r, g, b, a, out_ptr);
}

static inline void store_rgba8_u8(BlendOutput *output, npy_intp index,
                                  __m256 r, __m256 g, __m256 b, __m256 a) {
    const __m256 scale = _mm256_set1_ps(255.0f);
    __m256i ri = _mm256_cvtps_epi32(_mm256_mul_ps(r, scale));
    __m256i gi = _mm256_cvtps_epi32(_mm256_mul_ps(g, scale));
    __m256i bi = _mm256_cvtps_epi32(_mm256_mul_ps(b, scale));
    __m256i ai = _mm256_cvtps_epi32(_mm256_mul_ps(a, scale));

    // Signed saturation to 16 bits followed by unsigned byte saturation.
    __m256i rb = _mm256_packs_epi32(ri, bi);
    __m256i ga = _mm256_packs_epi32(gi, ai);
    __m256i rg = _mm256_unpacklo_epi16(rb, ga);
    __m256i ba = _mm256_unpackhi_epi16(rb, ga);
    __m256i bytes = _mm256_packus_epi16(rg, ba);
    __m256i packed = _mm256_unpacklo_epi16(bytes, _mm256_srli_si256(bytes, 8));
    _mm256_storeu_si256((__m256i *)(output->u8 + index * 4), packed);
}

static inline void load_rgba4_f32_to_unit_f32_sse(const float *p, __m128 inv255,
                                                  __m128 *r, __m128 *g, __m128 *b,
                                                  __m128 *a) {
    __m128 row0 = _mm_loadu_ps(p + 0);
    __m128 row1 = _mm_loadu_ps(p + 4);
    __m128 row2 = _mm_loadu_ps(p + 8);
    __m128 row3 = _mm_loadu_ps(p + 12);

    __m128 t0 = _mm_unpacklo_ps(row0, row1);
    __m128 t1 = _mm_unpackhi_ps(row0, row1);
    __m128 t2 = _mm_unpacklo_ps(row2, row3);
    __m128 t3 = _mm_unpackhi_ps(row2, row3);

    *r = _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)), inv255);
    *g = _mm_mul_ps(_mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)), inv255);
    *b = _mm_mul_ps(_mm_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)), inv255);
    *a = _mm_mul_ps(_mm_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)), inv255);
}

static inline void load_rgb4_f32_to_unit_f32_sse(const float *p, __m128 inv255,
                                                 __m128 *r, __m128 *g, __m128 *b) {
    __m128 v0 = _mm_loadu_ps(p + 0);
    __m128 v1 = _mm_loadu_ps(p + 4);
    __m128 v2 = _mm_loadu_ps(p + 8);

    __m128 r01 = _mm_shuffle_ps(v0, v0, _MM_SHUFFLE(3, 3, 0, 0));
    __m128 r23 = _mm_shuffle_ps(v1, v2, _MM_SHUFFLE(1, 1, 2, 2));
    __m128 g01 = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(0, 0, 1, 1));
    __m128 g23 = _mm_shuffle_ps(v1, v2, _MM_SHUFFLE(2, 2, 3, 3));
    __m128 b01 = _mm_shuffle_ps(v0, v1, _MM_SHUFFLE(1, 1, 2, 2));
    __m128 b23 = _mm_shuffle_ps(v2, v2, _MM_SHUFFLE(3, 3, 0, 0));

    *r = _mm_mul_ps(_mm_shuffle_ps(r01, r23, _MM_SHUFFLE(2, 0, 2, 0)), inv255);
    *g = _mm_mul_ps(_mm_shuffle_ps(g01, g23, _MM_SHUFFLE(2, 0, 2, 0)), inv255);
    *b = _mm_mul_ps(_mm_shuffle_ps(b01, b23, _MM_SHUFFLE(2, 0, 2, 0)), inv255);
}

static inline void store_rgb4_f32_from_unit_sse(float *p, __m128 r, __m128 g, __m128 b) {
    const __m128 scale = _mm_set1_ps(255.0f);
    r = _mm_mul_ps(r, scale);
    g = _mm_mul_ps(g, scale);
    b = _mm_mul_ps(b, scale);
    __m128 rg01 = _mm_unpacklo_ps(r, g);
    __m128 br01 = _mm_unpacklo_ps(b, r);
    __m128 gb01 = _mm_unpacklo_ps(g, b);
    __m128 rg23 = _mm_unpackhi_ps(r, g);
    __m128 br23 = _mm_unpackhi_ps(b, r);
    __m128 gb23 = _mm_unpackhi_ps(g, b);
    _mm_storeu_ps(p,     _mm_shuffle_ps(rg01, br01, _MM_SHUFFLE(3, 0, 1, 0)));
    _mm_storeu_ps(p + 4, _mm_shuffle_ps(gb01, rg23, _MM_SHUFFLE(1, 0, 3, 2)));
    _mm_storeu_ps(p + 8, _mm_shuffle_ps(br23, gb23, _MM_SHUFFLE(3, 2, 3, 0)));
}

static inline void store_rgba4_f32_from_unit_sse(float *p, __m128 r, __m128 g, __m128 b,
                                                 __m128 a) {
    __m128 scale = _mm_set1_ps(255.0f);
    r = _mm_mul_ps(r, scale);
    g = _mm_mul_ps(g, scale);
    b = _mm_mul_ps(b, scale);
    a = _mm_mul_ps(a, scale);

    __m128 t0 = _mm_unpacklo_ps(r, g);
    __m128 t1 = _mm_unpackhi_ps(r, g);
    __m128 t2 = _mm_unpacklo_ps(b, a);
    __m128 t3 = _mm_unpackhi_ps(b, a);

    __m128 row0 = _mm_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 row1 = _mm_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m128 row2 = _mm_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 row3 = _mm_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

    _mm_storeu_ps(p + 0, row0);
    _mm_storeu_ps(p + 4, row1);
    _mm_storeu_ps(p + 8, row2);
    _mm_storeu_ps(p + 12, row3);
}

static inline void load_rgb8_f32_to_unit_f32_avx2(const float *p, __m128 inv255,
                                                  __m256 *r, __m256 *g, __m256 *b) {
    __m128 r0, g0, b0;
    __m128 r1, g1, b1;
    load_rgb4_f32_to_unit_f32_sse(p, inv255, &r0, &g0, &b0);
    load_rgb4_f32_to_unit_f32_sse(p + 12, inv255, &r1, &g1, &b1);
    *r = _mm256_set_m128(r1, r0);
    *g = _mm256_set_m128(g1, g0);
    *b = _mm256_set_m128(b1, b0);
}

static inline void load_rgba8_f32_to_unit_f32_avx2(const float *p, __m256 inv255,
                                                   __m256 *r, __m256 *g, __m256 *b,
                                                   __m256 *a) {
    __m256 p01 = _mm256_loadu_ps(p);
    __m256 p23 = _mm256_loadu_ps(p + 8);
    __m256 p45 = _mm256_loadu_ps(p + 16);
    __m256 p67 = _mm256_loadu_ps(p + 24);

    // Put pixels 0-3 in the low lanes and pixels 4-7 in the high lanes.
    __m256 p04 = _mm256_permute2f128_ps(p01, p45, 0x20);
    __m256 p15 = _mm256_permute2f128_ps(p01, p45, 0x31);
    __m256 p26 = _mm256_permute2f128_ps(p23, p67, 0x20);
    __m256 p37 = _mm256_permute2f128_ps(p23, p67, 0x31);

    __m256 rg01 = _mm256_unpacklo_ps(p04, p15);
    __m256 ba01 = _mm256_unpackhi_ps(p04, p15);
    __m256 rg23 = _mm256_unpacklo_ps(p26, p37);
    __m256 ba23 = _mm256_unpackhi_ps(p26, p37);

    *r = _mm256_mul_ps(_mm256_shuffle_ps(rg01, rg23, _MM_SHUFFLE(1, 0, 1, 0)), inv255);
    *g = _mm256_mul_ps(_mm256_shuffle_ps(rg01, rg23, _MM_SHUFFLE(3, 2, 3, 2)), inv255);
    *b = _mm256_mul_ps(_mm256_shuffle_ps(ba01, ba23, _MM_SHUFFLE(1, 0, 1, 0)), inv255);
    *a = _mm256_mul_ps(_mm256_shuffle_ps(ba01, ba23, _MM_SHUFFLE(3, 2, 3, 2)), inv255);
}

static inline void store_rgba8_f32_from_unit_avx2(float *p, __m256 r, __m256 g, __m256 b,
                                                  __m256 a) {
    const __m256 scale = _mm256_set1_ps(255.0f);
    __m256 rg01 = _mm256_unpacklo_ps(_mm256_mul_ps(r, scale), _mm256_mul_ps(g, scale));
    __m256 rg23 = _mm256_unpackhi_ps(_mm256_mul_ps(r, scale), _mm256_mul_ps(g, scale));
    __m256 ba01 = _mm256_unpacklo_ps(_mm256_mul_ps(b, scale), _mm256_mul_ps(a, scale));
    __m256 ba23 = _mm256_unpackhi_ps(_mm256_mul_ps(b, scale), _mm256_mul_ps(a, scale));

    __m256 p04 = _mm256_shuffle_ps(rg01, ba01, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 p15 = _mm256_shuffle_ps(rg01, ba01, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 p26 = _mm256_shuffle_ps(rg23, ba23, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 p37 = _mm256_shuffle_ps(rg23, ba23, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(p,      _mm256_permute2f128_ps(p04, p15, 0x20));
    _mm256_storeu_ps(p + 8,  _mm256_permute2f128_ps(p26, p37, 0x20));
    _mm256_storeu_ps(p + 16, _mm256_permute2f128_ps(p04, p15, 0x31));
    _mm256_storeu_ps(p + 24, _mm256_permute2f128_ps(p26, p37, 0x31));
}

/* ---------- SSE4.2 skeleton (process 4 pixels via manual loads) ---------- */

static inline __m128 load4_u8_to_unit_f32(const uint8_t *p) {
    /* p[0..3] are consecutive bytes (for im_alpha) */
    __m128i v8  = _mm_cvtsi32_si128(*(const int*)p);  /* 4 bytes into xmm */
    __m128i v16 = _mm_cvtepu8_epi16(v8);              /* widen to 8 x u16, we use low 4 */
    __m128i v32 = _mm_cvtepu16_epi32(v16);
    return _mm_mul_ps(_mm_cvtepi32_ps(v32), _mm_set1_ps(1.0f/255.0f));
}

static inline __m128 clamp01_ps128(__m128 x) {
    return _mm_min_ps(_mm_max_ps(x, _mm_set1_ps(0.0f)), _mm_set1_ps(1.0f));
}

static inline void load_rgba4_u8_to_u32_sse(const uint8_t *p,
                                            __m128i *r, __m128i *g,
                                            __m128i *b, __m128i *a) {
    __m128i pixels = _mm_loadu_si128((const __m128i *)p);
    *r = _mm_shuffle_epi8(pixels, _mm_load_si128((const __m128i *)k_mask_rgba_r));
    *g = _mm_shuffle_epi8(pixels, _mm_load_si128((const __m128i *)k_mask_rgba_g));
    *b = _mm_shuffle_epi8(pixels, _mm_load_si128((const __m128i *)k_mask_rgba_b));
    *a = _mm_shuffle_epi8(pixels, _mm_load_si128((const __m128i *)k_mask_rgba_a));
}

static inline void load_rgba4_u8_to_unit_f32_sse(const uint8_t *p, __m128 inv255,
                                                 __m128 *r, __m128 *g, __m128 *b,
                                                 __m128 *a) {
    __m128i ri, gi, bi, ai;
    load_rgba4_u8_to_u32_sse(p, &ri, &gi, &bi, &ai);
    *r = u32_to_unit_f32_sse(ri, inv255);
    *g = u32_to_unit_f32_sse(gi, inv255);
    *b = u32_to_unit_f32_sse(bi, inv255);
    *a = u32_to_unit_f32_sse(ai, inv255);
}

static inline __m128i load_rgb4_u8_bytes_sse(const uint8_t *p) {
    __m128i lo = _mm_loadl_epi64((const __m128i*)p);
    __m128i hi = _mm_cvtsi32_si128(*(const int*)(p + 8));
    return _mm_unpacklo_epi64(lo, hi);
}

static inline void load_rgb4_u8_to_unit_f32_sse(const uint8_t *p, __m128 inv255,
                                                __m128 *r, __m128 *g, __m128 *b) {
    __m128i pixels = load_rgb4_u8_bytes_sse(p);
    const __m128i mask_r = _mm_load_si128((const __m128i *)k_mask_rgb_r);
    const __m128i mask_g = _mm_load_si128((const __m128i *)k_mask_rgb_g);
    const __m128i mask_b = _mm_load_si128((const __m128i *)k_mask_rgb_b);

    __m128i r8 = _mm_shuffle_epi8(pixels, mask_r);
    __m128i g8 = _mm_shuffle_epi8(pixels, mask_g);
    __m128i b8 = _mm_shuffle_epi8(pixels, mask_b);

    *r = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(r8)), inv255);
    *g = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(g8)), inv255);
    *b = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(b8)), inv255);
}

static inline void load_rgb4_u8_to_u32_sse_from_ptr(const uint8_t *p, __m128i *r,
                                                    __m128i *g, __m128i *b) {
    __m128i pixels = load_rgb4_u8_bytes_sse(p);
    const __m128i mask_r = _mm_load_si128((const __m128i *)k_mask_rgb_r);
    const __m128i mask_g = _mm_load_si128((const __m128i *)k_mask_rgb_g);
    const __m128i mask_b = _mm_load_si128((const __m128i *)k_mask_rgb_b);

    __m128i r8 = _mm_shuffle_epi8(pixels, mask_r);
    __m128i g8 = _mm_shuffle_epi8(pixels, mask_g);
    __m128i b8 = _mm_shuffle_epi8(pixels, mask_b);

    *r = _mm_cvtepu8_epi32(r8);
    *g = _mm_cvtepu8_epi32(g8);
    *b = _mm_cvtepu8_epi32(b8);
}

static inline void load_rgb4_u8_to_u32_sse_with_alpha(const uint8_t *p, __m128i *r,
                                                      __m128i *g, __m128i *b,
                                                      __m128i *a) {
    load_rgb4_u8_to_u32_sse_from_ptr(p, r, g, b);
    *a = _mm_set1_epi32(255);
}

static inline __m128 nan_to_num_ps128(__m128 x) {
    __m128 cmp = _mm_cmpord_ps(x, x); /* 0 for NaN lanes */
    return _mm_blendv_ps(_mm_set1_ps(0.0f), x, cmp);
}

static inline __m128 mul_add_ps128(__m128 a, __m128 b, __m128 c) {
#ifdef __FMA__
    return _mm_fmadd_ps(a, b, c);
#else
    return _mm_add_ps(_mm_mul_ps(a, b), c);
#endif
}

static inline __m128 fnmadd_ps128(__m128 a, __m128 b, __m128 c) {
#ifdef __FMA__
    return _mm_fnmadd_ps(a, b, c);
#else
    return _mm_sub_ps(c, _mm_mul_ps(a, b));
#endif
}
#endif

static inline float clamp01(float value) {
    if (value < 0.0f) {
        return 0.0f;
    }
    if (value > 1.0f) {
        return 1.0f;
    }
    return value;
}

static inline float read_channel_u8(const uint8_t *data, npy_intp index) {
    return ((float)data[index]) / 255.0f;
}

static inline float read_channel_f32(const float *data, npy_intp index) {
    return data[index] / 255.0f;
}

static inline float read_channel(const BlendArray *array, npy_intp index) {
    if (array->is_uint8) {
        return read_channel_u8(array->u8, index);
    }
    return read_channel_f32(array->f32, index);
}

static inline void write_channel_u8(uint8_t *data, npy_intp index, float value) {
    float scaled = value * 255.0f;
    if (scaled < 0.0f) {
        scaled = 0.0f;
    } else if (scaled > 255.0f) {
        scaled = 255.0f;
    }
    data[index] = (uint8_t)lroundf(scaled);
}

static inline void write_channel_f32(float *data, npy_intp index, float value) {
    data[index] = value * 255.0f;
}

static inline void write_channel(BlendOutput *output, npy_intp index, float value) {
    if (output->is_uint8) {
        write_channel_u8(output->u8, index, value);
        return;
    }
    write_channel_f32(output->f32, index, value);
}

#if SIMD_BLEND_MODES_X86
static inline int ptr_is_aligned(const void *ptr, uintptr_t alignment) {
    return (((uintptr_t)ptr) & (alignment - 1)) == 0;
}

static inline __m128i pack_two_unit_f32_avx2_to_u8(__m256 lo, __m256 hi) {
    const __m256 scale = _mm256_set1_ps(255.0f);
    const __m256 zero_ps = _mm256_set1_ps(0.0f);
    const __m256 max_ps = _mm256_set1_ps(255.0f);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max255 = _mm256_set1_epi32(255);

    __m256i lo_i = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(lo, scale),
                                                                  zero_ps), max_ps));
    __m256i hi_i = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(hi, scale),
                                                                  zero_ps), max_ps));
    lo_i = _mm256_min_epi32(_mm256_max_epi32(lo_i, zero), max255);
    hi_i = _mm256_min_epi32(_mm256_max_epi32(hi_i, zero), max255);

    __m128i lo_0 = _mm256_castsi256_si128(lo_i);
    __m128i lo_1 = _mm256_extracti128_si256(lo_i, 1);
    __m128i hi_0 = _mm256_castsi256_si128(hi_i);
    __m128i hi_1 = _mm256_extracti128_si256(hi_i, 1);
    __m128i lo_16 = _mm_packus_epi32(lo_0, lo_1);
    __m128i hi_16 = _mm_packus_epi32(hi_0, hi_1);
    return _mm_packus_epi16(lo_16, hi_16);
}

static inline __m128i pack_unit_f32_sse_to_u8(__m128 value) {
    const __m128 scale = _mm_set1_ps(255.0f);
    const __m128 zero_ps = _mm_set1_ps(0.0f);
    const __m128 max_ps = _mm_set1_ps(255.0f);
    const __m128i zero = _mm_setzero_si128();
    const __m128i max255 = _mm_set1_epi32(255);

    __m128i value_i = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(value, scale),
                                                           zero_ps), max_ps));
    value_i = _mm_min_epi32(_mm_max_epi32(value_i, zero), max255);
    value_i = _mm_packus_epi32(value_i, zero);
    return _mm_packus_epi16(value_i, zero);
}

SIMD_BLEND_MODES_SPECIALIZE __m256 blend_flat_ps256(__m256 in_c, __m256 layer_c, __m256 opacity,
                                      __m256 one, blend_comp_fn256 comp_avx,
                                      int clip_output) {
    __m256 comp = comp_avx(in_c, layer_c);
    __m256 out = mul_add_ps256(comp, opacity,
                               _mm256_mul_ps(in_c, _mm256_sub_ps(one, opacity)));
    if (clip_output) {
        out = clamp01_ps(out);
    }
    return out;
}

SIMD_BLEND_MODES_SPECIALIZE __m128 blend_flat_ps128(__m128 in_c, __m128 layer_c, __m128 opacity,
                                      __m128 one, blend_comp_fn128 comp_sse,
                                      int clip_output) {
    __m128 comp = comp_sse(in_c, layer_c);
    __m128 out = mul_add_ps128(comp, opacity, _mm_mul_ps(in_c, _mm_sub_ps(one, opacity)));
    if (clip_output) {
        out = clamp01_ps128(out);
    }
    return out;
}

static inline __m256 load_f32x8(const float *p, int aligned) {
    if (aligned) {
        return _mm256_load_ps(p);
    }
    return _mm256_loadu_ps(p);
}

static inline void store_f32x8(float *p, __m256 value, int aligned) {
    if (aligned) {
        _mm256_store_ps(p, value);
        return;
    }
    _mm256_storeu_ps(p, value);
}

static inline __m128 load_f32x4(const float *p, int aligned) {
    if (aligned) {
        return _mm_load_ps(p);
    }
    return _mm_loadu_ps(p);
}

static inline void store_f32x4(float *p, __m128 value, int aligned) {
    if (aligned) {
        _mm_store_ps(p, value);
        return;
    }
    _mm_storeu_ps(p, value);
}

static inline void load_rgb4_u8(const uint8_t *data, int channels, npy_intp index,
                                __m128 *r, __m128 *g, __m128 *b) {
    if (channels == 3) {
        const uint8_t *p = data + (index * channels);
        load_rgb4_u8_to_unit_f32_sse(p, _mm_set1_ps(1.0f / 255.0f), r, g, b);
        return;
    }
    if (channels == 4) {
        const uint8_t *p = data + (index * channels);
        __m128 a_unused;
        load_rgba4_u8_to_unit_f32_sse(p, _mm_set1_ps(1.0f / 255.0f), r, g, b, &a_unused);
        return;
    }

    npy_intp base0 = (index + 0) * channels;
    npy_intp base1 = (index + 1) * channels;
    npy_intp base2 = (index + 2) * channels;
    npy_intp base3 = (index + 3) * channels;

    float r0 = read_channel_u8(data, base0 + 0);
    float g0 = read_channel_u8(data, base0 + 1);
    float b0 = read_channel_u8(data, base0 + 2);
    float r1 = read_channel_u8(data, base1 + 0);
    float g1 = read_channel_u8(data, base1 + 1);
    float b1 = read_channel_u8(data, base1 + 2);
    float r2 = read_channel_u8(data, base2 + 0);
    float g2 = read_channel_u8(data, base2 + 1);
    float b2 = read_channel_u8(data, base2 + 2);
    float r3 = read_channel_u8(data, base3 + 0);
    float g3 = read_channel_u8(data, base3 + 1);
    float b3 = read_channel_u8(data, base3 + 2);

    *r = _mm_set_ps(r3, r2, r1, r0);
    *g = _mm_set_ps(g3, g2, g1, g0);
    *b = _mm_set_ps(b3, b2, b1, b0);
}

static inline void load_rgb4_u8_to_u32_sse(const uint8_t *data, int channels, npy_intp index,
                                           __m128i *r, __m128i *g, __m128i *b) {
    if (channels == 3) {
        const uint8_t *p = data + (index * channels);
        load_rgb4_u8_to_u32_sse_from_ptr(p, r, g, b);
        return;
    }
    if (channels == 4) {
        const uint8_t *p = data + (index * channels);
        __m128i a_unused;
        load_rgba4_u8_to_u32_sse(p, r, g, b, &a_unused);
        return;
    }

    npy_intp base0 = (index + 0) * channels;
    npy_intp base1 = (index + 1) * channels;
    npy_intp base2 = (index + 2) * channels;
    npy_intp base3 = (index + 3) * channels;

    uint32_t r0 = data[base0 + 0];
    uint32_t g0 = data[base0 + 1];
    uint32_t b0 = data[base0 + 2];
    uint32_t r1 = data[base1 + 0];
    uint32_t g1 = data[base1 + 1];
    uint32_t b1 = data[base1 + 2];
    uint32_t r2 = data[base2 + 0];
    uint32_t g2 = data[base2 + 1];
    uint32_t b2 = data[base2 + 2];
    uint32_t r3 = data[base3 + 0];
    uint32_t g3 = data[base3 + 1];
    uint32_t b3 = data[base3 + 2];

    *r = _mm_set_epi32((int)r3, (int)r2, (int)r1, (int)r0);
    *g = _mm_set_epi32((int)g3, (int)g2, (int)g1, (int)g0);
    *b = _mm_set_epi32((int)b3, (int)b2, (int)b1, (int)b0);
}

static inline void load_rgb4(const BlendArray *array, npy_intp index,
                             __m128 *r, __m128 *g, __m128 *b) {
    npy_intp base0 = (index + 0) * array->channels;
    npy_intp base1 = (index + 1) * array->channels;
    npy_intp base2 = (index + 2) * array->channels;
    npy_intp base3 = (index + 3) * array->channels;

    float r0 = read_channel(array, base0 + 0);
    float g0 = read_channel(array, base0 + 1);
    float b0 = read_channel(array, base0 + 2);
    float r1 = read_channel(array, base1 + 0);
    float g1 = read_channel(array, base1 + 1);
    float b1 = read_channel(array, base1 + 2);
    float r2 = read_channel(array, base2 + 0);
    float g2 = read_channel(array, base2 + 1);
    float b2 = read_channel(array, base2 + 2);
    float r3 = read_channel(array, base3 + 0);
    float g3 = read_channel(array, base3 + 1);
    float b3 = read_channel(array, base3 + 2);

    *r = _mm_set_ps(r3, r2, r1, r0);
    *g = _mm_set_ps(g3, g2, g1, g0);
    *b = _mm_set_ps(b3, b2, b1, b0);
}

static inline __m128 load_alpha4(const BlendArray *array, npy_intp index) {
    if (array->channels == 4) {
        npy_intp base0 = (index + 0) * array->channels + 3;
        npy_intp base1 = (index + 1) * array->channels + 3;
        npy_intp base2 = (index + 2) * array->channels + 3;
        npy_intp base3 = (index + 3) * array->channels + 3;
        float a0 = read_channel(array, base0);
        float a1 = read_channel(array, base1);
        float a2 = read_channel(array, base2);
        float a3 = read_channel(array, base3);
        return _mm_set_ps(a3, a2, a1, a0);
    }
    return _mm_set1_ps(1.0f);
}

static inline void store_rgb4(BlendOutput *output, npy_intp index,
                              __m128 r, __m128 g, __m128 b) {
    if (output->is_uint8) {
        uint8_t *out_ptr = output->u8 + (index * 3);
        store_unit_f32_to_u8_rgb4(r, g, b, out_ptr);
    } else {
        float *out_ptr = output->f32 + index * 3;
        store_rgb4_f32_from_unit_sse(out_ptr, r, g, b);
    }
}

static inline void store_alpha4(BlendOutput *output, npy_intp index, __m128 a) {
    if (output->channels != 4) {
        return;
    }
    float av[4];
    _mm_storeu_ps(av, a);
    for (int i = 0; i < 4; ++i) {
        npy_intp base = (index + i) * output->channels + 3;
        write_channel(output, base, av[i]);
    }
}

static inline void load_rgb8(const BlendArray *array, npy_intp index,
                             __m256 *r, __m256 *g, __m256 *b) {
    float rv[8];
    float gv[8];
    float bv[8];
    for (int i = 0; i < 8; ++i) {
        npy_intp base = (index + i) * array->channels;
        rv[i] = read_channel(array, base + 0);
        gv[i] = read_channel(array, base + 1);
        bv[i] = read_channel(array, base + 2);
    }
    *r = _mm256_set_ps(rv[7], rv[6], rv[5], rv[4], rv[3], rv[2], rv[1], rv[0]);
    *g = _mm256_set_ps(gv[7], gv[6], gv[5], gv[4], gv[3], gv[2], gv[1], gv[0]);
    *b = _mm256_set_ps(bv[7], bv[6], bv[5], bv[4], bv[3], bv[2], bv[1], bv[0]);
}

static inline void load_rgb8_u8(const uint8_t *data, int channels, npy_intp index,
                                __m256 *r, __m256 *g, __m256 *b) {
    if (channels == 3) {
        __m128 r0, g0, b0;
        __m128 r1, g1, b1;
        __m128 inv255 = _mm_set1_ps(1.0f / 255.0f);
        load_rgb4_u8_to_unit_f32_sse(data + (index * channels), inv255, &r0, &g0, &b0);
        load_rgb4_u8_to_unit_f32_sse(data + ((index + 4) * channels), inv255, &r1, &g1,
                                     &b1);
        *r = _mm256_set_m128(r1, r0);
        *g = _mm256_set_m128(g1, g0);
        *b = _mm256_set_m128(b1, b0);
        return;
    }
    if (channels == 4) {
        __m256 a_unused;
        load_rgba8_u8_to_unit_f32_avx2(data + (index * channels), _mm256_set1_ps(1.0f / 255.0f),
                                       r, g, b, &a_unused);
        return;
    }

    float rv[8];
    float gv[8];
    float bv[8];
    for (int i = 0; i < 8; ++i) {
        npy_intp base = (index + i) * channels;
        rv[i] = read_channel_u8(data, base + 0);
        gv[i] = read_channel_u8(data, base + 1);
        bv[i] = read_channel_u8(data, base + 2);
    }
    *r = _mm256_set_ps(rv[7], rv[6], rv[5], rv[4], rv[3], rv[2], rv[1], rv[0]);
    *g = _mm256_set_ps(gv[7], gv[6], gv[5], gv[4], gv[3], gv[2], gv[1], gv[0]);
    *b = _mm256_set_ps(bv[7], bv[6], bv[5], bv[4], bv[3], bv[2], bv[1], bv[0]);
}

static inline void load_rgb8_u8_to_u32_avx2(const uint8_t *data, int channels, npy_intp index,
                                            __m256i *r, __m256i *g, __m256i *b) {
    if (channels == 3) {
        __m128i r0, g0, b0;
        __m128i r1, g1, b1;
        load_rgb4_u8_to_u32_sse_from_ptr(data + (index * channels), &r0, &g0, &b0);
        load_rgb4_u8_to_u32_sse_from_ptr(data + ((index + 4) * channels), &r1, &g1, &b1);
        *r = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
        *g = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
        *b = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
        return;
    }
    if (channels == 4) {
        __m256i a_unused;
        load_rgba8_u8_to_u32_avx2(data + (index * channels), r, g, b, &a_unused);
        return;
    }

    uint32_t rv[8];
    uint32_t gv[8];
    uint32_t bv[8];
    for (int i = 0; i < 8; ++i) {
        npy_intp base = (index + i) * channels;
        rv[i] = data[base + 0];
        gv[i] = data[base + 1];
        bv[i] = data[base + 2];
    }
    *r = _mm256_set_epi32((int)rv[7], (int)rv[6], (int)rv[5], (int)rv[4],
                          (int)rv[3], (int)rv[2], (int)rv[1], (int)rv[0]);
    *g = _mm256_set_epi32((int)gv[7], (int)gv[6], (int)gv[5], (int)gv[4],
                          (int)gv[3], (int)gv[2], (int)gv[1], (int)gv[0]);
    *b = _mm256_set_epi32((int)bv[7], (int)bv[6], (int)bv[5], (int)bv[4],
                          (int)bv[3], (int)bv[2], (int)bv[1], (int)bv[0]);
}

static inline void load_rgb8_u8_to_u32_avx2_with_alpha(const uint8_t *data, npy_intp index,
                                                       __m256i *r, __m256i *g, __m256i *b,
                                                       __m256i *a) {
    __m128i r0, g0, b0;
    __m128i r1, g1, b1;
    load_rgb4_u8_to_u32_sse_from_ptr(data + (index * 3), &r0, &g0, &b0);
    load_rgb4_u8_to_u32_sse_from_ptr(data + ((index + 4) * 3), &r1, &g1, &b1);
    *r = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
    *g = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
    *b = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
    *a = _mm256_set1_epi32(255);
}

static inline __m256 load_alpha8(const BlendArray *array, npy_intp index) {
    if (array->channels == 4) {
        float av[8];
        for (int i = 0; i < 8; ++i) {
            npy_intp base = (index + i) * array->channels + 3;
            av[i] = read_channel(array, base);
        }
        return _mm256_set_ps(av[7], av[6], av[5], av[4], av[3], av[2], av[1], av[0]);
    }
    return _mm256_set1_ps(1.0f);
}

static inline void store_rgb8(BlendOutput *output, npy_intp index,
                              __m256 r, __m256 g, __m256 b) {
    if (output->is_uint8) {
        uint8_t *out_ptr = output->u8 + (index * 3);
        __m128 r0 = _mm256_castps256_ps128(r);
        __m128 r1 = _mm256_extractf128_ps(r, 1);
        __m128 g0 = _mm256_castps256_ps128(g);
        __m128 g1 = _mm256_extractf128_ps(g, 1);
        __m128 b0 = _mm256_castps256_ps128(b);
        __m128 b1 = _mm256_extractf128_ps(b, 1);

        store_unit_f32_to_u8_rgb4(r0, g0, b0, out_ptr);
        store_unit_f32_to_u8_rgb4(r1, g1, b1, out_ptr + 12);
    } else {
        float *out_ptr = output->f32 + index * 3;
        store_rgb4_f32_from_unit_sse(out_ptr, _mm256_castps256_ps128(r),
                                     _mm256_castps256_ps128(g), _mm256_castps256_ps128(b));
        store_rgb4_f32_from_unit_sse(out_ptr + 12, _mm256_extractf128_ps(r, 1),
                                     _mm256_extractf128_ps(g, 1), _mm256_extractf128_ps(b, 1));
    }
}

static inline void store_alpha8(BlendOutput *output, npy_intp index, __m256 a) {
    if (output->channels != 4) {
        return;
    }
    float av[8];
    _mm256_storeu_ps(av, a);
    for (int i = 0; i < 8; ++i) {
        npy_intp base = (index + i) * output->channels + 3;
        write_channel(output, base, av[i]);
    }
}
#endif

static inline void release_blend_inputs(BlendArray *background, BlendArray *foreground) {
    Py_DECREF(background->array);
    Py_DECREF(foreground->array);
}

static inline int parse_blend_inputs(PyObject *args,
                              BlendArray *background,
                              BlendArray *foreground,
                              float *opacity,
                              npy_intp *height,
                              npy_intp *width,
                              const char **kernel_name,
                              PyObject **kernel_hold) {
    PyObject *background_obj = NULL;
    PyObject *foreground_obj = NULL;
    PyObject *opacity_obj = NULL;
    PyObject *kernel_obj = NULL;
    PyObject *kernel_value_obj = NULL;
    const char *kernel_value = NULL;

    if (!PyArg_ParseTuple(args, "OO|OO", &background_obj, &foreground_obj, &opacity_obj,
                          &kernel_obj)) {
        return 0;
    }

    background->array = (PyArrayObject *)PyArray_FromAny(
        background_obj, NULL, 3, 3, NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!background->array) {
        return 0;
    }

    foreground->array = (PyArrayObject *)PyArray_FromAny(
        foreground_obj, NULL, 3, 3, NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!foreground->array) {
        Py_DECREF(background->array);
        return 0;
    }

    int bg_type = PyArray_TYPE(background->array);
    int fg_type = PyArray_TYPE(foreground->array);
    if (!((bg_type == NPY_UINT8 || bg_type == NPY_FLOAT32) &&
          (fg_type == NPY_UINT8 || fg_type == NPY_FLOAT32))) {
        PyErr_SetString(PyExc_TypeError, "inputs must be uint8 or float32 numpy arrays");
        Py_DECREF(background->array);
        Py_DECREF(foreground->array);
        return 0;
    }

    background->channels = (int)PyArray_DIM(background->array, 2);
    foreground->channels = (int)PyArray_DIM(foreground->array, 2);
    if (!((background->channels == 3 || background->channels == 4) &&
          (foreground->channels == 3 || foreground->channels == 4))) {
        PyErr_SetString(PyExc_ValueError, "inputs must have 3 or 4 channels");
        Py_DECREF(background->array);
        Py_DECREF(foreground->array);
        return 0;
    }

    *height = PyArray_DIM(background->array, 0);
    *width = PyArray_DIM(background->array, 1);
    if (*height != PyArray_DIM(foreground->array, 0) ||
        *width != PyArray_DIM(foreground->array, 1)) {
        PyErr_SetString(PyExc_ValueError, "background and foreground must match in height and width");
        Py_DECREF(background->array);
        Py_DECREF(foreground->array);
        return 0;
    }

    if (!opacity_obj) {
        *opacity = 1.0f;
    } else if (PyUnicode_Check(opacity_obj) && !kernel_obj) {
        kernel_obj = opacity_obj;
        *opacity = 1.0f;
    } else {
        *opacity = (float)PyFloat_AsDouble(opacity_obj);
        if (PyErr_Occurred()) {
            Py_DECREF(background->array);
            Py_DECREF(foreground->array);
            return 0;
        }
    }

    if (kernel_obj) {
        if (PyUnicode_Check(kernel_obj)) {
            kernel_value = PyUnicode_AsUTF8(kernel_obj);
        } else {
            kernel_value_obj = PyObject_GetAttrString(kernel_obj, "value");
            if (kernel_value_obj && PyUnicode_Check(kernel_value_obj)) {
                kernel_value = PyUnicode_AsUTF8(kernel_value_obj);
            }
        }

        if (!kernel_value) {
            Py_XDECREF(kernel_value_obj);
            PyErr_SetString(PyExc_TypeError, "kernel must be a string or KernelKind");
            Py_DECREF(background->array);
            Py_DECREF(foreground->array);
            return 0;
        }
    }

    background->is_uint8 = (bg_type == NPY_UINT8);
    foreground->is_uint8 = (fg_type == NPY_UINT8);
    background->u8 = background->is_uint8 ? (const uint8_t *)PyArray_DATA(background->array) : NULL;
    background->f32 = background->is_uint8 ? NULL : (const float *)PyArray_DATA(background->array);
    foreground->u8 = foreground->is_uint8 ? (const uint8_t *)PyArray_DATA(foreground->array) : NULL;
    foreground->f32 = foreground->is_uint8 ? NULL : (const float *)PyArray_DATA(foreground->array);

    if (kernel_name) {
        *kernel_name = kernel_value;
    }
    if (kernel_hold) {
        *kernel_hold = kernel_value_obj;
    } else {
        Py_XDECREF(kernel_value_obj);
    }

    return 1;
}

static inline int alloc_output(const BlendArray *background,
                               npy_intp height,
                               npy_intp width,
                               BlendOutput *output) {
    npy_intp dims[3] = {height, width, background->channels};
    int out_type = background->is_uint8 ? NPY_UINT8 : NPY_FLOAT32;
    PyArrayObject *output_array = (PyArrayObject *)PyArray_SimpleNew(3, dims, out_type);
    if (!output_array) {
        return 0;
    }

    output->array = output_array;
    output->channels = background->channels;
    output->is_uint8 = background->is_uint8;
    output->u8 = output->is_uint8 ? (uint8_t *)PyArray_DATA(output_array) : NULL;
    output->f32 = output->is_uint8 ? NULL : (float *)PyArray_DATA(output_array);
    return 1;
}

static inline int copy_background(const BlendArray *background, BlendOutput *output,
                                  npy_intp height, npy_intp width) {
    if (!alloc_output(background, height, width, output)) {
        return 0;
    }
    size_t bytes = (size_t)height * (size_t)width * (size_t)background->channels *
                   (background->is_uint8 ? sizeof(uint8_t) : sizeof(float));
    memcpy(background->is_uint8 ? (void *)output->u8 : (void *)output->f32,
           background->is_uint8 ? (const void *)background->u8 : (const void *)background->f32,
           bytes);
    return 1;
}

SIMD_BLEND_MODES_SPECIALIZE PyObject *blend_ratio_mode_simd(PyObject *args,
                                       blend_comp_fn comp_scalar,
                                       blend_comp_fn128 comp_sse,
                                       blend_comp_fn256 comp_avx,
                                       blend_comp_fn128_u8 comp_sse_u8,
                                       blend_comp_fn256_u8 comp_avx_u8,
                                       int clip_output) {
    BlendArray background = {0};
    BlendArray foreground = {0};
    float opacity = 0.0f;
    npy_intp height = 0;
    npy_intp width = 0;
    const char *kernel_name = NULL;
    PyObject *kernel_hold = NULL;

    if (!parse_blend_inputs(args, &background, &foreground, &opacity, &height, &width,
                            &kernel_name, &kernel_hold)) {
        return NULL;
    }

    BlendOutput output = {0};
    if (opacity <= 0.0f) {
        if (!copy_background(&background, &output, height, width)) {
            release_blend_inputs(&background, &foreground);
            return NULL;
        }
        release_blend_inputs(&background, &foreground);
        return (PyObject *)output.array;
    }

    if (!alloc_output(&background, height, width, &output)) {
        Py_XDECREF(kernel_hold);
        release_blend_inputs(&background, &foreground);
        return NULL;
    }

    kernel_kind kernel = pick_kernel(kernel_name);

    npy_intp pixels = height * width;
    npy_intp index = 0;
    NPY_BEGIN_ALLOW_THREADS
#if SIMD_BLEND_MODES_X86
    const __m128 one = _mm_set1_ps(1.0f);
    const __m256 one256 = _mm256_set1_ps(1.0f);
    const __m128 opacity128 = _mm_set1_ps(opacity);
    const __m256 opacity256 = _mm256_set1_ps(opacity);
    const __m128 inv255128 = _mm_set1_ps(1.0f / 255.0f);
    const __m256 inv255256 = _mm256_set1_ps(1.0f / 255.0f);

    if (background.channels == 3 && foreground.channels == 3) {
        const npy_intp elements = pixels * 3;
        npy_intp elem = 0;

#if defined(__AVX2__)
        if (kernel == KERNEL_AVX2) {
            if (background.is_uint8 && foreground.is_uint8 &&
                    ptr_is_aligned(background.u8, 16) &&
                    ptr_is_aligned(foreground.u8, 16) &&
                    ptr_is_aligned(output.u8, 16)) {
                for (; elem + 15 < elements; elem += 16) {
                    __m128i in_bytes = _mm_load_si128((const __m128i *)(background.u8 + elem));
                    __m128i layer_bytes = _mm_load_si128((const __m128i *)(foreground.u8 + elem));
                    __m256i in_lo_u = _mm256_cvtepu8_epi32(in_bytes);
                    __m256i layer_lo_u = _mm256_cvtepu8_epi32(layer_bytes);
                    __m128i in_hi_bytes = _mm_srli_si128(in_bytes, 8);
                    __m128i layer_hi_bytes = _mm_srli_si128(layer_bytes, 8);
                    __m256i in_hi_u = _mm256_cvtepu8_epi32(in_hi_bytes);
                    __m256i layer_hi_u = _mm256_cvtepu8_epi32(layer_hi_bytes);
                    __m256 in_lo = u32_to_unit_f32_avx2(in_lo_u, inv255256);
                    __m256 in_hi = u32_to_unit_f32_avx2(in_hi_u, inv255256);
                    __m256 comp_lo = comp_avx_u8 ? comp_avx_u8(in_lo_u, layer_lo_u, inv255256) :
                                      comp_avx(in_lo, u32_to_unit_f32_avx2(layer_lo_u, inv255256));
                    __m256 comp_hi = comp_avx_u8 ? comp_avx_u8(in_hi_u, layer_hi_u, inv255256) :
                                      comp_avx(in_hi, u32_to_unit_f32_avx2(layer_hi_u, inv255256));
                    __m256 out_lo = mul_add_ps256(comp_lo, opacity256,
                                                  _mm256_mul_ps(in_lo,
                                                               _mm256_sub_ps(one256, opacity256)));
                    __m256 out_hi = mul_add_ps256(comp_hi, opacity256,
                                                  _mm256_mul_ps(in_hi,
                                                               _mm256_sub_ps(one256, opacity256)));
                    if (clip_output) {
                        out_lo = clamp01_ps(out_lo);
                        out_hi = clamp01_ps(out_hi);
                    }
                    _mm_store_si128((__m128i *)(output.u8 + elem),
                                    pack_two_unit_f32_avx2_to_u8(out_lo, out_hi));
                }
            } else if (!background.is_uint8 && !foreground.is_uint8) {
                int bg_aligned = ptr_is_aligned(background.f32, 32);
                int fg_aligned = ptr_is_aligned(foreground.f32, 32);
                int out_aligned = ptr_is_aligned(output.f32, 32);
                for (; elem + 7 < elements; elem += 8) {
                    __m256 in_c = _mm256_mul_ps(load_f32x8(background.f32 + elem, bg_aligned),
                                                inv255256);
                    __m256 layer_c = _mm256_mul_ps(load_f32x8(foreground.f32 + elem, fg_aligned),
                                                   inv255256);
                    __m256 out_c = blend_flat_ps256(in_c, layer_c, opacity256, one256,
                                                    comp_avx, clip_output);
                    store_f32x8(output.f32 + elem, _mm256_mul_ps(out_c,
                                                                 _mm256_set1_ps(255.0f)),
                                out_aligned);
                }
            } else if (background.is_uint8 && !foreground.is_uint8) {
                int bg_aligned = ptr_is_aligned(background.u8, 16);
                int fg_aligned = ptr_is_aligned(foreground.f32, 32);
                int out_aligned = ptr_is_aligned(output.u8, 16);
                for (; elem + 15 < elements; elem += 16) {
                    __m128i in_bytes = bg_aligned ?
                        _mm_load_si128((const __m128i *)(background.u8 + elem)) :
                        _mm_loadu_si128((const __m128i *)(background.u8 + elem));
                    __m256i in_lo_u = _mm256_cvtepu8_epi32(in_bytes);
                    __m256i in_hi_u = _mm256_cvtepu8_epi32(_mm_srli_si128(in_bytes, 8));
                    __m256 in_lo = u32_to_unit_f32_avx2(in_lo_u, inv255256);
                    __m256 in_hi = u32_to_unit_f32_avx2(in_hi_u, inv255256);
                    __m256 layer_lo = _mm256_mul_ps(load_f32x8(foreground.f32 + elem, fg_aligned),
                                                    inv255256);
                    __m256 layer_hi = _mm256_mul_ps(load_f32x8(foreground.f32 + elem + 8,
                                                               fg_aligned),
                                                    inv255256);
                    __m256 out_lo = blend_flat_ps256(in_lo, layer_lo, opacity256, one256,
                                                     comp_avx, clip_output);
                    __m256 out_hi = blend_flat_ps256(in_hi, layer_hi, opacity256, one256,
                                                     comp_avx, clip_output);
                    __m128i packed = pack_two_unit_f32_avx2_to_u8(out_lo, out_hi);
                    if (out_aligned) {
                        _mm_store_si128((__m128i *)(output.u8 + elem), packed);
                    } else {
                        _mm_storeu_si128((__m128i *)(output.u8 + elem), packed);
                    }
                }
            } else if (!background.is_uint8 && foreground.is_uint8) {
                int bg_aligned = ptr_is_aligned(background.f32, 32);
                int fg_aligned = ptr_is_aligned(foreground.u8, 16);
                int out_aligned = ptr_is_aligned(output.f32, 32);
                for (; elem + 15 < elements; elem += 16) {
                    __m128i layer_bytes = fg_aligned ?
                        _mm_load_si128((const __m128i *)(foreground.u8 + elem)) :
                        _mm_loadu_si128((const __m128i *)(foreground.u8 + elem));
                    __m256i layer_lo_u = _mm256_cvtepu8_epi32(layer_bytes);
                    __m256i layer_hi_u = _mm256_cvtepu8_epi32(_mm_srli_si128(layer_bytes, 8));
                    __m256 in_lo = _mm256_mul_ps(load_f32x8(background.f32 + elem, bg_aligned),
                                                 inv255256);
                    __m256 in_hi = _mm256_mul_ps(load_f32x8(background.f32 + elem + 8,
                                                            bg_aligned),
                                                 inv255256);
                    __m256 layer_lo = u32_to_unit_f32_avx2(layer_lo_u, inv255256);
                    __m256 layer_hi = u32_to_unit_f32_avx2(layer_hi_u, inv255256);
                    __m256 out_lo = blend_flat_ps256(in_lo, layer_lo, opacity256, one256,
                                                     comp_avx, clip_output);
                    __m256 out_hi = blend_flat_ps256(in_hi, layer_hi, opacity256, one256,
                                                     comp_avx, clip_output);
                    store_f32x8(output.f32 + elem, _mm256_mul_ps(out_lo,
                                                                 _mm256_set1_ps(255.0f)),
                                out_aligned);
                    store_f32x8(output.f32 + elem + 8, _mm256_mul_ps(out_hi,
                                                                     _mm256_set1_ps(255.0f)),
                                out_aligned);
                }
            }
        }
#endif

#if defined(__SSE4_1__)
        if (elem == 0 && (kernel == KERNEL_SSE42 || kernel == KERNEL_AVX2)) {
            if (background.is_uint8 && foreground.is_uint8 &&
                    ptr_is_aligned(background.u8, 16) &&
                    ptr_is_aligned(foreground.u8, 16) &&
                    ptr_is_aligned(output.u8, 16)) {
                for (; elem + 15 < elements; elem += 16) {
                    __m128i in_bytes = _mm_load_si128((const __m128i *)(background.u8 + elem));
                    __m128i layer_bytes = _mm_load_si128((const __m128i *)(foreground.u8 + elem));
                    __m128i in_u0 = _mm_cvtepu8_epi32(in_bytes);
                    __m128i layer_u0 = _mm_cvtepu8_epi32(layer_bytes);
                    __m128i in_u1 = _mm_cvtepu8_epi32(_mm_srli_si128(in_bytes, 4));
                    __m128i layer_u1 = _mm_cvtepu8_epi32(_mm_srli_si128(layer_bytes, 4));
                    __m128i in_u2 = _mm_cvtepu8_epi32(_mm_srli_si128(in_bytes, 8));
                    __m128i layer_u2 = _mm_cvtepu8_epi32(_mm_srli_si128(layer_bytes, 8));
                    __m128i in_u3 = _mm_cvtepu8_epi32(_mm_srli_si128(in_bytes, 12));
                    __m128i layer_u3 = _mm_cvtepu8_epi32(_mm_srli_si128(layer_bytes, 12));

                    __m128 in_c0 = u32_to_unit_f32_sse(in_u0, inv255128);
                    __m128 in_c1 = u32_to_unit_f32_sse(in_u1, inv255128);
                    __m128 in_c2 = u32_to_unit_f32_sse(in_u2, inv255128);
                    __m128 in_c3 = u32_to_unit_f32_sse(in_u3, inv255128);
                    __m128 comp0 = comp_sse_u8 ? comp_sse_u8(in_u0, layer_u0, inv255128) :
                                   comp_sse(in_c0, u32_to_unit_f32_sse(layer_u0, inv255128));
                    __m128 comp1 = comp_sse_u8 ? comp_sse_u8(in_u1, layer_u1, inv255128) :
                                   comp_sse(in_c1, u32_to_unit_f32_sse(layer_u1, inv255128));
                    __m128 comp2 = comp_sse_u8 ? comp_sse_u8(in_u2, layer_u2, inv255128) :
                                   comp_sse(in_c2, u32_to_unit_f32_sse(layer_u2, inv255128));
                    __m128 comp3 = comp_sse_u8 ? comp_sse_u8(in_u3, layer_u3, inv255128) :
                                   comp_sse(in_c3, u32_to_unit_f32_sse(layer_u3, inv255128));
                    __m128 out_c0 = mul_add_ps128(comp0, opacity128,
                                                  _mm_mul_ps(in_c0,
                                                             _mm_sub_ps(one, opacity128)));
                    __m128 out_c1 = mul_add_ps128(comp1, opacity128,
                                                  _mm_mul_ps(in_c1,
                                                             _mm_sub_ps(one, opacity128)));
                    __m128 out_c2 = mul_add_ps128(comp2, opacity128,
                                                  _mm_mul_ps(in_c2,
                                                             _mm_sub_ps(one, opacity128)));
                    __m128 out_c3 = mul_add_ps128(comp3, opacity128,
                                                  _mm_mul_ps(in_c3,
                                                             _mm_sub_ps(one, opacity128)));
                    if (clip_output) {
                        out_c0 = clamp01_ps128(out_c0);
                        out_c1 = clamp01_ps128(out_c1);
                        out_c2 = clamp01_ps128(out_c2);
                        out_c3 = clamp01_ps128(out_c3);
                    }
                    uint32_t packed0 = (uint32_t)_mm_cvtsi128_si32(
                        pack_unit_f32_sse_to_u8(out_c0));
                    uint32_t packed1 = (uint32_t)_mm_cvtsi128_si32(
                        pack_unit_f32_sse_to_u8(out_c1));
                    uint32_t packed2 = (uint32_t)_mm_cvtsi128_si32(
                        pack_unit_f32_sse_to_u8(out_c2));
                    uint32_t packed3 = (uint32_t)_mm_cvtsi128_si32(
                        pack_unit_f32_sse_to_u8(out_c3));
                    memcpy(output.u8 + elem, &packed0, sizeof(packed0));
                    memcpy(output.u8 + elem + 4, &packed1, sizeof(packed1));
                    memcpy(output.u8 + elem + 8, &packed2, sizeof(packed2));
                    memcpy(output.u8 + elem + 12, &packed3, sizeof(packed3));
                }
            } else if (!background.is_uint8 && !foreground.is_uint8) {
                int bg_aligned = ptr_is_aligned(background.f32, 16);
                int fg_aligned = ptr_is_aligned(foreground.f32, 16);
                int out_aligned = ptr_is_aligned(output.f32, 16);
                for (; elem + 3 < elements; elem += 4) {
                    __m128 in_c = _mm_mul_ps(load_f32x4(background.f32 + elem, bg_aligned),
                                             inv255128);
                    __m128 layer_c = _mm_mul_ps(load_f32x4(foreground.f32 + elem, fg_aligned),
                                                inv255128);
                    __m128 out_c = blend_flat_ps128(in_c, layer_c, opacity128, one,
                                                    comp_sse, clip_output);
                    store_f32x4(output.f32 + elem, _mm_mul_ps(out_c, _mm_set1_ps(255.0f)),
                                out_aligned);
                }
            }
        }
#endif

        if (elem > 0) {
            if (background.is_uint8) {
                const uint8_t *bg = background.u8;
                uint8_t *out = output.u8;
                if (foreground.is_uint8) {
                    const uint8_t *fg = foreground.u8;
                    for (; elem < elements; ++elem) {
                        float in_c = read_channel_u8(bg, elem);
                        float layer_c = read_channel_u8(fg, elem);
                        float out_c = comp_scalar(in_c, layer_c) * opacity +
                                      in_c * (1.0f - opacity);
                        if (clip_output) {
                            out_c = clamp01(out_c);
                        }
                        write_channel_u8(out, elem, out_c);
                    }
                } else {
                    const float *fg = foreground.f32;
                    for (; elem < elements; ++elem) {
                        float in_c = read_channel_u8(bg, elem);
                        float layer_c = read_channel_f32(fg, elem);
                        float out_c = comp_scalar(in_c, layer_c) * opacity +
                                      in_c * (1.0f - opacity);
                        if (clip_output) {
                            out_c = clamp01(out_c);
                        }
                        write_channel_u8(out, elem, out_c);
                    }
                }
            } else {
                const float *bg = background.f32;
                float *out = output.f32;
                if (foreground.is_uint8) {
                    const uint8_t *fg = foreground.u8;
                    for (; elem < elements; ++elem) {
                        float in_c = read_channel_f32(bg, elem);
                        float layer_c = read_channel_u8(fg, elem);
                        float out_c = comp_scalar(in_c, layer_c) * opacity +
                                      in_c * (1.0f - opacity);
                        if (clip_output) {
                            out_c = clamp01(out_c);
                        }
                        write_channel_f32(out, elem, out_c);
                    }
                } else {
                    const float *fg = foreground.f32;
                    for (; elem < elements; ++elem) {
                        float in_c = read_channel_f32(bg, elem);
                        float layer_c = read_channel_f32(fg, elem);
                        float out_c = comp_scalar(in_c, layer_c) * opacity +
                                      in_c * (1.0f - opacity);
                        if (clip_output) {
                            out_c = clamp01(out_c);
                        }
                        write_channel_f32(out, elem, out_c);
                    }
                }
            }
            index = pixels;
        }
    }

#if defined(__AVX2__)
    if (index < pixels && kernel == KERNEL_AVX2) {
        const npy_intp prefetch_distance = 16;
        if (background.is_uint8) {
            if (foreground.is_uint8) {
                if (comp_avx_u8) {
                    for (; index + 7 < pixels; index += 8) {
                        npy_intp prefetch_index = index + prefetch_distance;
                        _mm_prefetch((const char *)(background.u8 + (prefetch_index * background.channels)),
                                     _MM_HINT_T0);
                        _mm_prefetch((const char *)(foreground.u8 + (prefetch_index * foreground.channels)),
                                     _MM_HINT_T0);

                        __m256i in_r_u, in_g_u, in_b_u, in_a_u;
                        __m256i layer_r_u, layer_g_u, layer_b_u, layer_a_u;
                        __m256 in_r, in_g, in_b, in_a;
                        __m256 layer_a;

                        if (background.channels == 4) {
                            load_rgba8_u8_to_u32_avx2(
                                background.u8 + (index * background.channels),
                                &in_r_u,
                                &in_g_u,
                                &in_b_u,
                                &in_a_u
                            );
                            in_a = u32_to_unit_f32_avx2(in_a_u, inv255256);
                        } else {
                            load_rgb8_u8_to_u32_avx2_with_alpha(background.u8, index,
                                                                &in_r_u, &in_g_u, &in_b_u,
                                                                &in_a_u);
                            in_a = u32_to_unit_f32_avx2(in_a_u, inv255256);
                        }
                        in_r = u32_to_unit_f32_avx2(in_r_u, inv255256);
                        in_g = u32_to_unit_f32_avx2(in_g_u, inv255256);
                        in_b = u32_to_unit_f32_avx2(in_b_u, inv255256);

                        if (foreground.channels == 4) {
                            load_rgba8_u8_to_u32_avx2(
                                foreground.u8 + (index * foreground.channels),
                                &layer_r_u,
                                &layer_g_u,
                                &layer_b_u,
                                &layer_a_u
                            );
                            layer_a = u32_to_unit_f32_avx2(layer_a_u, inv255256);
                        } else {
                            load_rgb8_u8_to_u32_avx2_with_alpha(foreground.u8, index,
                                                                &layer_r_u, &layer_g_u,
                                                                &layer_b_u, &layer_a_u);
                            layer_a = u32_to_unit_f32_avx2(layer_a_u, inv255256);
                        }

                        __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(in_a, layer_a), opacity256);
                        __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, in_a), comp_alpha, in_a);
                        __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
                        __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
                        ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

                        __m256 comp_r = comp_avx_u8(in_r_u, layer_r_u, inv255256);
                        __m256 comp_g = comp_avx_u8(in_g_u, layer_g_u, inv255256);
                        __m256 comp_b = comp_avx_u8(in_b_u, layer_b_u, inv255256);

                        __m256 out_r = mul_add_ps256(comp_r, ratio,
                                                     _mm256_mul_ps(in_r, _mm256_sub_ps(one256, ratio)));
                        __m256 out_g = mul_add_ps256(comp_g, ratio,
                                                     _mm256_mul_ps(in_g, _mm256_sub_ps(one256, ratio)));
                        __m256 out_b = mul_add_ps256(comp_b, ratio,
                                                     _mm256_mul_ps(in_b, _mm256_sub_ps(one256, ratio)));

                        if (clip_output) {
                            out_r = _mm256_min_ps(_mm256_max_ps(out_r, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                            out_g = _mm256_min_ps(_mm256_max_ps(out_g, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                            out_b = _mm256_min_ps(_mm256_max_ps(out_b, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                        }

                        if (output.channels == 4) {
                            store_rgba8_u8(&output, index, out_r, out_g, out_b, in_a);
                        } else {
                            store_rgb8(&output, index, out_r, out_g, out_b);
                            store_alpha8(&output, index, in_a);
                        }
                    }
                } else {
                    for (; index + 7 < pixels; index += 8) {
                        npy_intp prefetch_index = index + prefetch_distance;
                        _mm_prefetch((const char *)(background.u8 + (prefetch_index * background.channels)),
                                     _MM_HINT_T0);
                        _mm_prefetch((const char *)(foreground.u8 + (prefetch_index * foreground.channels)),
                                     _MM_HINT_T0);

                        __m256 in_r, in_g, in_b, in_a;
                        __m256 layer_r, layer_g, layer_b, layer_a;
                        if (background.channels == 4) {
                            load_rgba8_u8_to_unit_f32_avx2(
                                background.u8 + (index * background.channels),
                                inv255256,
                                &in_r,
                                &in_g,
                                &in_b,
                                &in_a
                            );
                        } else {
                            load_rgb8_u8(background.u8, background.channels, index,
                                         &in_r, &in_g, &in_b);
                            in_a = _mm256_set1_ps(1.0f);
                        }

                        if (foreground.channels == 4) {
                            load_rgba8_u8_to_unit_f32_avx2(
                                foreground.u8 + (index * foreground.channels),
                                inv255256,
                                &layer_r,
                                &layer_g,
                                &layer_b,
                                &layer_a
                            );
                        } else {
                            load_rgb8_u8(foreground.u8, foreground.channels, index,
                                         &layer_r, &layer_g, &layer_b);
                            layer_a = _mm256_set1_ps(1.0f);
                        }

                        __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(in_a, layer_a), opacity256);
                        __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, in_a), comp_alpha, in_a);
                        __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
                        __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
                        ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

                        __m256 comp_r = comp_avx(in_r, layer_r);
                        __m256 comp_g = comp_avx(in_g, layer_g);
                        __m256 comp_b = comp_avx(in_b, layer_b);

                        __m256 out_r = mul_add_ps256(comp_r, ratio,
                                                     _mm256_mul_ps(in_r, _mm256_sub_ps(one256, ratio)));
                        __m256 out_g = mul_add_ps256(comp_g, ratio,
                                                     _mm256_mul_ps(in_g, _mm256_sub_ps(one256, ratio)));
                        __m256 out_b = mul_add_ps256(comp_b, ratio,
                                                     _mm256_mul_ps(in_b, _mm256_sub_ps(one256, ratio)));

                        if (clip_output) {
                            out_r = _mm256_min_ps(_mm256_max_ps(out_r, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                            out_g = _mm256_min_ps(_mm256_max_ps(out_g, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                            out_b = _mm256_min_ps(_mm256_max_ps(out_b, _mm256_set1_ps(0.0f)),
                                                  _mm256_set1_ps(1.0f));
                        }

                        if (output.channels == 4) {
                            store_rgba8_u8(&output, index, out_r, out_g, out_b, in_a);
                        } else {
                            store_rgb8(&output, index, out_r, out_g, out_b);
                            store_alpha8(&output, index, in_a);
                        }
                    }
                }
            } else {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.u8 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.f32 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_u8_to_unit_f32_avx2(
                            background.u8 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_u8(background.u8, background.channels, index, &in_r, &in_g, &in_b);
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm256_set1_ps(1.0f);
                    }

                    __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(in_a, layer_a), opacity256);
                    __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, in_a), comp_alpha, in_a);
                    __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
                    __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
                    ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

                    __m256 comp_r = comp_avx(in_r, layer_r);
                    __m256 comp_g = comp_avx(in_g, layer_g);
                    __m256 comp_b = comp_avx(in_b, layer_b);

                    __m256 out_r = mul_add_ps256(comp_r, ratio,
                                                 _mm256_mul_ps(in_r, _mm256_sub_ps(one256, ratio)));
                    __m256 out_g = mul_add_ps256(comp_g, ratio,
                                                 _mm256_mul_ps(in_g, _mm256_sub_ps(one256, ratio)));
                    __m256 out_b = mul_add_ps256(comp_b, ratio,
                                                 _mm256_mul_ps(in_b, _mm256_sub_ps(one256, ratio)));

                    if (clip_output) {
                        out_r = _mm256_min_ps(_mm256_max_ps(out_r, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_g = _mm256_min_ps(_mm256_max_ps(out_g, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_b = _mm256_min_ps(_mm256_max_ps(out_b, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba8_u8(&output, index, out_r, out_g, out_b, in_a);
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, in_a);
                    }
                }
            }
        } else {
            if (foreground.is_uint8) {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.f32 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.u8 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_u8_to_unit_f32_avx2(
                            foreground.u8 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_u8(foreground.u8, foreground.channels, index,
                                     &layer_r, &layer_g, &layer_b);
                        layer_a = _mm256_set1_ps(1.0f);
                    }

                    __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(in_a, layer_a), opacity256);
                    __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, in_a), comp_alpha, in_a);
                    __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
                    __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
                    ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

                    __m256 comp_r = comp_avx(in_r, layer_r);
                    __m256 comp_g = comp_avx(in_g, layer_g);
                    __m256 comp_b = comp_avx(in_b, layer_b);

                    __m256 out_r = mul_add_ps256(comp_r, ratio,
                                                 _mm256_mul_ps(in_r, _mm256_sub_ps(one256, ratio)));
                    __m256 out_g = mul_add_ps256(comp_g, ratio,
                                                 _mm256_mul_ps(in_g, _mm256_sub_ps(one256, ratio)));
                    __m256 out_b = mul_add_ps256(comp_b, ratio,
                                                 _mm256_mul_ps(in_b, _mm256_sub_ps(one256, ratio)));

                    if (clip_output) {
                        out_r = _mm256_min_ps(_mm256_max_ps(out_r, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_g = _mm256_min_ps(_mm256_max_ps(out_g, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_b = _mm256_min_ps(_mm256_max_ps(out_b, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba8_f32_from_unit_avx2(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            in_a
                        );
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, in_a);
                    }
                }
            } else {
                for (; index + 7 < pixels; index += 8) {
                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm256_set1_ps(1.0f);
                    }

                    __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(in_a, layer_a), opacity256);
                    __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, in_a), comp_alpha, in_a);
                    __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
                    __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
                    ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

                    __m256 comp_r = comp_avx(in_r, layer_r);
                    __m256 comp_g = comp_avx(in_g, layer_g);
                    __m256 comp_b = comp_avx(in_b, layer_b);

                    __m256 out_r = mul_add_ps256(comp_r, ratio,
                                                 _mm256_mul_ps(in_r, _mm256_sub_ps(one256, ratio)));
                    __m256 out_g = mul_add_ps256(comp_g, ratio,
                                                 _mm256_mul_ps(in_g, _mm256_sub_ps(one256, ratio)));
                    __m256 out_b = mul_add_ps256(comp_b, ratio,
                                                 _mm256_mul_ps(in_b, _mm256_sub_ps(one256, ratio)));

                    if (clip_output) {
                        out_r = _mm256_min_ps(_mm256_max_ps(out_r, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_g = _mm256_min_ps(_mm256_max_ps(out_g, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                        out_b = _mm256_min_ps(_mm256_max_ps(out_b, _mm256_set1_ps(0.0f)),
                                              _mm256_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba8_f32_from_unit_avx2(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            in_a
                        );
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, in_a);
                    }
                }
            }
        }
    }
#endif

#if defined(__SSE4_1__)
    if (kernel == KERNEL_SSE42 || kernel == KERNEL_AVX2) {
        if (background.is_uint8) {
            if (foreground.is_uint8) {
                if (comp_sse_u8) {
                    for (; index + 3 < pixels; index += 4) {
                        __m128i in_r_u, in_g_u, in_b_u, in_a_u;
                        __m128i layer_r_u, layer_g_u, layer_b_u, layer_a_u;
                        __m128 in_r, in_g, in_b, in_a;
                        __m128 layer_a;

                        if (background.channels == 4) {
                            load_rgba4_u8_to_u32_sse(
                                background.u8 + (index * background.channels),
                                &in_r_u,
                                &in_g_u,
                                &in_b_u,
                                &in_a_u
                            );
                            in_a = u32_to_unit_f32_sse(in_a_u, inv255128);
                        } else {
                            load_rgb4_u8_to_u32_sse_with_alpha(
                                background.u8 + (index * background.channels),
                                &in_r_u,
                                &in_g_u,
                                &in_b_u,
                                &in_a_u
                            );
                            in_a = u32_to_unit_f32_sse(in_a_u, inv255128);
                        }
                        in_r = u32_to_unit_f32_sse(in_r_u, inv255128);
                        in_g = u32_to_unit_f32_sse(in_g_u, inv255128);
                        in_b = u32_to_unit_f32_sse(in_b_u, inv255128);

                        if (foreground.channels == 4) {
                            load_rgba4_u8_to_u32_sse(
                                foreground.u8 + (index * foreground.channels),
                                &layer_r_u,
                                &layer_g_u,
                                &layer_b_u,
                                &layer_a_u
                            );
                            layer_a = u32_to_unit_f32_sse(layer_a_u, inv255128);
                        } else {
                            load_rgb4_u8_to_u32_sse_with_alpha(
                                foreground.u8 + (index * foreground.channels),
                                &layer_r_u,
                                &layer_g_u,
                                &layer_b_u,
                                &layer_a_u
                            );
                            layer_a = u32_to_unit_f32_sse(layer_a_u, inv255128);
                        }

                        __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(in_a, layer_a), opacity128);
                        __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one, in_a), comp_alpha, in_a);
                        __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
                        __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
                        ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

                        __m128 comp_r = comp_sse_u8(in_r_u, layer_r_u, inv255128);
                        __m128 comp_g = comp_sse_u8(in_g_u, layer_g_u, inv255128);
                        __m128 comp_b = comp_sse_u8(in_b_u, layer_b_u, inv255128);

                        __m128 out_r = mul_add_ps128(comp_r, ratio,
                                                     _mm_mul_ps(in_r, _mm_sub_ps(one, ratio)));
                        __m128 out_g = mul_add_ps128(comp_g, ratio,
                                                     _mm_mul_ps(in_g, _mm_sub_ps(one, ratio)));
                        __m128 out_b = mul_add_ps128(comp_b, ratio,
                                                     _mm_mul_ps(in_b, _mm_sub_ps(one, ratio)));

                        if (clip_output) {
                            out_r = _mm_min_ps(_mm_max_ps(out_r, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                            out_g = _mm_min_ps(_mm_max_ps(out_g, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                            out_b = _mm_min_ps(_mm_max_ps(out_b, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                        }

                        if (output.channels == 4) {
                            store_rgba4_u8(&output, index, out_r, out_g, out_b, in_a);
                        } else {
                            store_rgb4(&output, index, out_r, out_g, out_b);
                            store_alpha4(&output, index, in_a);
                        }
                    }
                } else {
                    for (; index + 3 < pixels; index += 4) {
                        __m128 in_r, in_g, in_b, in_a;
                        __m128 layer_r, layer_g, layer_b, layer_a;
                        if (background.channels == 4) {
                            load_rgba4_u8_to_unit_f32_sse(
                                background.u8 + (index * background.channels),
                                inv255128,
                                &in_r,
                                &in_g,
                                &in_b,
                                &in_a
                            );
                        } else {
                            load_rgb4_u8(background.u8, background.channels, index,
                                         &in_r, &in_g, &in_b);
                            in_a = _mm_set1_ps(1.0f);
                        }

                        if (foreground.channels == 4) {
                            load_rgba4_u8_to_unit_f32_sse(
                                foreground.u8 + (index * foreground.channels),
                                inv255128,
                                &layer_r,
                                &layer_g,
                                &layer_b,
                                &layer_a
                            );
                        } else {
                            load_rgb4_u8(foreground.u8, foreground.channels, index,
                                         &layer_r, &layer_g, &layer_b);
                            layer_a = _mm_set1_ps(1.0f);
                        }

                        __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(in_a, layer_a), opacity128);
                        __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one, in_a), comp_alpha, in_a);
                        __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
                        __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
                        ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

                        __m128 comp_r = comp_sse(in_r, layer_r);
                        __m128 comp_g = comp_sse(in_g, layer_g);
                        __m128 comp_b = comp_sse(in_b, layer_b);

                        __m128 out_r = mul_add_ps128(comp_r, ratio,
                                                     _mm_mul_ps(in_r, _mm_sub_ps(one, ratio)));
                        __m128 out_g = mul_add_ps128(comp_g, ratio,
                                                     _mm_mul_ps(in_g, _mm_sub_ps(one, ratio)));
                        __m128 out_b = mul_add_ps128(comp_b, ratio,
                                                     _mm_mul_ps(in_b, _mm_sub_ps(one, ratio)));

                        if (clip_output) {
                            out_r = _mm_min_ps(_mm_max_ps(out_r, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                            out_g = _mm_min_ps(_mm_max_ps(out_g, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                            out_b = _mm_min_ps(_mm_max_ps(out_b, _mm_set1_ps(0.0f)),
                                               _mm_set1_ps(1.0f));
                        }

                        if (output.channels == 4) {
                            store_rgba4_u8(&output, index, out_r, out_g, out_b, in_a);
                        } else {
                            store_rgb4(&output, index, out_r, out_g, out_b);
                            store_alpha4(&output, index, in_a);
                        }
                    }
                }
            } else {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_u8_to_unit_f32_sse(
                            background.u8 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_u8(background.u8, background.channels, index,
                                     &in_r, &in_g, &in_b);
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm_set1_ps(1.0f);
                    }

                    __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(in_a, layer_a), opacity128);
                    __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one, in_a), comp_alpha, in_a);
                    __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
                    __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
                    ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

                    __m128 comp_r = comp_sse(in_r, layer_r);
                    __m128 comp_g = comp_sse(in_g, layer_g);
                    __m128 comp_b = comp_sse(in_b, layer_b);

                    __m128 out_r = mul_add_ps128(comp_r, ratio,
                                                 _mm_mul_ps(in_r, _mm_sub_ps(one, ratio)));
                    __m128 out_g = mul_add_ps128(comp_g, ratio,
                                                 _mm_mul_ps(in_g, _mm_sub_ps(one, ratio)));
                    __m128 out_b = mul_add_ps128(comp_b, ratio,
                                                 _mm_mul_ps(in_b, _mm_sub_ps(one, ratio)));

                    if (clip_output) {
                        out_r = _mm_min_ps(_mm_max_ps(out_r, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_g = _mm_min_ps(_mm_max_ps(out_g, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_b = _mm_min_ps(_mm_max_ps(out_b, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba4_u8(&output, index, out_r, out_g, out_b, in_a);
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, in_a);
                    }
                }
            }
        } else {
            if (foreground.is_uint8) {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_u8_to_unit_f32_sse(
                            foreground.u8 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_u8(foreground.u8, foreground.channels, index,
                                     &layer_r, &layer_g, &layer_b);
                        layer_a = _mm_set1_ps(1.0f);
                    }

                    __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(in_a, layer_a), opacity128);
                    __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one, in_a), comp_alpha, in_a);
                    __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
                    __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
                    ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

                    __m128 comp_r = comp_sse(in_r, layer_r);
                    __m128 comp_g = comp_sse(in_g, layer_g);
                    __m128 comp_b = comp_sse(in_b, layer_b);

                    __m128 out_r = mul_add_ps128(comp_r, ratio,
                                                 _mm_mul_ps(in_r, _mm_sub_ps(one, ratio)));
                    __m128 out_g = mul_add_ps128(comp_g, ratio,
                                                 _mm_mul_ps(in_g, _mm_sub_ps(one, ratio)));
                    __m128 out_b = mul_add_ps128(comp_b, ratio,
                                                 _mm_mul_ps(in_b, _mm_sub_ps(one, ratio)));

                    if (clip_output) {
                        out_r = _mm_min_ps(_mm_max_ps(out_r, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_g = _mm_min_ps(_mm_max_ps(out_g, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_b = _mm_min_ps(_mm_max_ps(out_b, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba4_f32_from_unit_sse(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            in_a
                        );
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, in_a);
                    }
                }
            } else {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm_set1_ps(1.0f);
                    }

                    __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(in_a, layer_a), opacity128);
                    __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one, in_a), comp_alpha, in_a);
                    __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
                    __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
                    ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

                    __m128 comp_r = comp_sse(in_r, layer_r);
                    __m128 comp_g = comp_sse(in_g, layer_g);
                    __m128 comp_b = comp_sse(in_b, layer_b);

                    __m128 out_r = mul_add_ps128(comp_r, ratio,
                                                 _mm_mul_ps(in_r, _mm_sub_ps(one, ratio)));
                    __m128 out_g = mul_add_ps128(comp_g, ratio,
                                                 _mm_mul_ps(in_g, _mm_sub_ps(one, ratio)));
                    __m128 out_b = mul_add_ps128(comp_b, ratio,
                                                 _mm_mul_ps(in_b, _mm_sub_ps(one, ratio)));

                    if (clip_output) {
                        out_r = _mm_min_ps(_mm_max_ps(out_r, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_g = _mm_min_ps(_mm_max_ps(out_g, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                        out_b = _mm_min_ps(_mm_max_ps(out_b, _mm_set1_ps(0.0f)),
                                           _mm_set1_ps(1.0f));
                    }

                    if (output.channels == 4) {
                        store_rgba4_f32_from_unit_sse(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            in_a
                        );
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, in_a);
                    }
                }
            }
        }
    }
#endif
#endif

    if (background.is_uint8) {
        const uint8_t *bg = background.u8;
        uint8_t *out = output.u8;
        if (foreground.is_uint8) {
            const uint8_t *fg = foreground.u8;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_u8(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_u8(fg, fg_offset + 3);
                }

                float comp_alpha = fminf(in_a, layer_a) * opacity;
                float new_alpha = in_a + (1.0f - in_a) * comp_alpha;
                float ratio = 0.0f;
                if (new_alpha > 0.0f) {
                    ratio = comp_alpha / new_alpha;
                }

                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_u8(bg, bg_offset + c);
                    float layer_c = read_channel_u8(fg, fg_offset + c);
                    float comp = comp_scalar(in_c, layer_c);
                    float out_c = comp * ratio + in_c * (1.0f - ratio);
                    if (clip_output) {
                        out_c = clamp01(out_c);
                    }
                    write_channel_u8(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    write_channel_u8(out, bg_offset + 3, in_a);
                }
            }
        } else {
            const float *fg = foreground.f32;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_u8(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_f32(fg, fg_offset + 3);
                }

                float comp_alpha = fminf(in_a, layer_a) * opacity;
                float new_alpha = in_a + (1.0f - in_a) * comp_alpha;
                float ratio = 0.0f;
                if (new_alpha > 0.0f) {
                    ratio = comp_alpha / new_alpha;
                }

                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_u8(bg, bg_offset + c);
                    float layer_c = read_channel_f32(fg, fg_offset + c);
                    float comp = comp_scalar(in_c, layer_c);
                    float out_c = comp * ratio + in_c * (1.0f - ratio);
                    if (clip_output) {
                        out_c = clamp01(out_c);
                    }
                    write_channel_u8(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    write_channel_u8(out, bg_offset + 3, in_a);
                }
            }
        }
    } else {
        const float *bg = background.f32;
        float *out = output.f32;
        if (foreground.is_uint8) {
            const uint8_t *fg = foreground.u8;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_f32(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_u8(fg, fg_offset + 3);
                }

                float comp_alpha = fminf(in_a, layer_a) * opacity;
                float new_alpha = in_a + (1.0f - in_a) * comp_alpha;
                float ratio = 0.0f;
                if (new_alpha > 0.0f) {
                    ratio = comp_alpha / new_alpha;
                }

                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_f32(bg, bg_offset + c);
                    float layer_c = read_channel_u8(fg, fg_offset + c);
                    float comp = comp_scalar(in_c, layer_c);
                    float out_c = comp * ratio + in_c * (1.0f - ratio);
                    if (clip_output) {
                        out_c = clamp01(out_c);
                    }
                    write_channel_f32(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    write_channel_f32(out, bg_offset + 3, in_a);
                }
            }
        } else {
            const float *fg = foreground.f32;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_f32(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_f32(fg, fg_offset + 3);
                }

                float comp_alpha = fminf(in_a, layer_a) * opacity;
                float new_alpha = in_a + (1.0f - in_a) * comp_alpha;
                float ratio = 0.0f;
                if (new_alpha > 0.0f) {
                    ratio = comp_alpha / new_alpha;
                }

                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_f32(bg, bg_offset + c);
                    float layer_c = read_channel_f32(fg, fg_offset + c);
                    float comp = comp_scalar(in_c, layer_c);
                    float out_c = comp * ratio + in_c * (1.0f - ratio);
                    if (clip_output) {
                        out_c = clamp01(out_c);
                    }
                    write_channel_f32(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    write_channel_f32(out, bg_offset + 3, in_a);
                }
            }
        }
    }
    NPY_END_ALLOW_THREADS
    Py_XDECREF(kernel_hold);
    release_blend_inputs(&background, &foreground);
    return (PyObject *)output.array;
}

#if SIMD_BLEND_MODES_X86 && (defined(__AVX2__) || defined(__SSE4_1__))
static inline int normal_rgb_u8_alpha(float opacity) {
    int alpha = (int)lroundf(opacity * 255.0f);
    if (alpha < 0) {
        return 0;
    }
    return alpha > 255 ? 255 : alpha;
}

static inline void normal_rgb_u8_remainder(const uint8_t *bg, const uint8_t *fg, uint8_t *out,
                                           npy_intp elem, npy_intp elements, int alpha) {
    for (; elem < elements; ++elem) {
        unsigned int sum = bg[elem] * (255 - alpha) + fg[elem] * alpha + 128;
        out[elem] = (uint8_t)((sum + (sum >> 8)) >> 8);
    }
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__AVX2__)
static inline __m256i normal_u8_mix_avx2(__m256i bg, __m256i fg,
                                           __m256i inv_alpha, __m256i alpha) {
    __m256i sum = _mm256_add_epi16(_mm256_mullo_epi16(bg, inv_alpha),
                                  _mm256_mullo_epi16(fg, alpha));
    // Round the division by 255. The largest intermediate is 65407.
    sum = _mm256_add_epi16(sum, _mm256_set1_epi16(128));
    return _mm256_srli_epi16(_mm256_add_epi16(sum, _mm256_srli_epi16(sum, 8)), 8);
}

static inline npy_intp normal_rgb_u8_avx2(const uint8_t *bg, const uint8_t *fg, uint8_t *out,
                                        npy_intp index, npy_intp pixels, float opacity) {
    int opacity_u8 = normal_rgb_u8_alpha(opacity);
    const __m256i alpha = _mm256_set1_epi16((short)opacity_u8);
    const __m256i inv_alpha = _mm256_set1_epi16((short)(255 - opacity_u8));
    const __m256i zero = _mm256_setzero_si256();
    // Match the fixed-point path's pixel coverage before handing off the scalar tail.
    npy_intp end = pixels - (pixels - index) % 8;
    npy_intp elements = end * 3;
    npy_intp elem = index * 3;
    for (; elem <= elements - 32; elem += 32) {
        __m256i bg_bytes = _mm256_loadu_si256((const __m256i *)(bg + elem));
        __m256i fg_bytes = _mm256_loadu_si256((const __m256i *)(fg + elem));
        __m256i lo = normal_u8_mix_avx2(_mm256_unpacklo_epi8(bg_bytes, zero),
                                        _mm256_unpacklo_epi8(fg_bytes, zero), inv_alpha, alpha);
        __m256i hi = normal_u8_mix_avx2(_mm256_unpackhi_epi8(bg_bytes, zero),
                                        _mm256_unpackhi_epi8(fg_bytes, zero), inv_alpha, alpha);
        _mm256_storeu_si256((__m256i *)(out + elem), _mm256_packus_epi16(lo, hi));
    }
    normal_rgb_u8_remainder(bg, fg, out, elem, elements, opacity_u8);
    return end;
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__SSE4_1__)
static inline __m128i normal_u8_mix_sse(__m128i bg, __m128i fg,
                                           __m128i inv_alpha, __m128i alpha) {
    __m128i sum = _mm_add_epi16(_mm_mullo_epi16(bg, inv_alpha),
                                  _mm_mullo_epi16(fg, alpha));
    // Round the division by 255. The largest intermediate is 65407.
    sum = _mm_add_epi16(sum, _mm_set1_epi16(128));
    return _mm_srli_epi16(_mm_add_epi16(sum, _mm_srli_epi16(sum, 8)), 8);
}

static inline npy_intp normal_rgb_u8_sse(const uint8_t *bg, const uint8_t *fg, uint8_t *out,
                                        npy_intp index, npy_intp pixels, float opacity) {
    int opacity_u8 = normal_rgb_u8_alpha(opacity);
    const __m128i alpha = _mm_set1_epi16((short)opacity_u8);
    const __m128i inv_alpha = _mm_set1_epi16((short)(255 - opacity_u8));
    const __m128i zero = _mm_setzero_si128();
    // Match the fixed-point path's pixel coverage before handing off the scalar tail.
    npy_intp end = pixels - (pixels - index) % 4;
    npy_intp elements = end * 3;
    npy_intp elem = index * 3;
    for (; elem <= elements - 16; elem += 16) {
        __m128i bg_bytes = _mm_loadu_si128((const __m128i *)(bg + elem));
        __m128i fg_bytes = _mm_loadu_si128((const __m128i *)(fg + elem));
        __m128i lo = normal_u8_mix_sse(_mm_unpacklo_epi8(bg_bytes, zero),
                                        _mm_unpacklo_epi8(fg_bytes, zero), inv_alpha, alpha);
        __m128i hi = normal_u8_mix_sse(_mm_unpackhi_epi8(bg_bytes, zero),
                                        _mm_unpackhi_epi8(fg_bytes, zero), inv_alpha, alpha);
        _mm_storeu_si128((__m128i *)(out + elem), _mm_packus_epi16(lo, hi));
    }
    normal_rgb_u8_remainder(bg, fg, out, elem, elements, opacity_u8);
    return end;
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__AVX2__)
static inline npy_intp normal_rgb_f32_avx2(const float *bg, const float *fg, float *out,
                                         npy_intp index, npy_intp pixels, float opacity) {
    const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
    const __m256 scale = _mm256_set1_ps(255.0f);
    const __m256 alpha = _mm256_set1_ps(opacity);
    const __m256 inv_alpha = _mm256_set1_ps(1.0f - opacity);
    npy_intp end = pixels - (pixels - index) % 8;
    for (npy_intp elem = index * 3; elem < end * 3; elem += 8) {
        __m256 bg_unit = _mm256_mul_ps(_mm256_loadu_ps(bg + elem), inv255);
        __m256 fg_unit = _mm256_mul_ps(_mm256_loadu_ps(fg + elem), inv255);
        __m256 mixed = mul_add_ps256(bg_unit, inv_alpha, _mm256_mul_ps(fg_unit, alpha));
        _mm256_storeu_ps(out + elem, _mm256_mul_ps(mixed, scale));
    }
    return end;
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__SSE4_1__)
static inline npy_intp normal_rgb_f32_sse(const float *bg, const float *fg, float *out,
                                         npy_intp index, npy_intp pixels, float opacity) {
    const __m128 inv255 = _mm_set1_ps(1.0f / 255.0f);
    const __m128 scale = _mm_set1_ps(255.0f);
    const __m128 alpha = _mm_set1_ps(opacity);
    const __m128 inv_alpha = _mm_set1_ps(1.0f - opacity);
    npy_intp end = pixels - (pixels - index) % 4;
    for (npy_intp elem = index * 3; elem < end * 3; elem += 4) {
        __m128 bg_unit = _mm_mul_ps(_mm_loadu_ps(bg + elem), inv255);
        __m128 fg_unit = _mm_mul_ps(_mm_loadu_ps(fg + elem), inv255);
        __m128 mixed = mul_add_ps128(bg_unit, inv_alpha, _mm_mul_ps(fg_unit, alpha));
        _mm_storeu_ps(out + elem, _mm_mul_ps(mixed, scale));
    }
    return end;
}
#endif

static inline PyObject *blend_normal_mode(PyObject *args) {
    BlendArray background = {0};
    BlendArray foreground = {0};
    float opacity = 0.0f;
    npy_intp height = 0;
    npy_intp width = 0;
    const char *kernel_name = NULL;
    PyObject *kernel_hold = NULL;

    if (!parse_blend_inputs(args, &background, &foreground, &opacity, &height, &width,
                            &kernel_name, &kernel_hold)) {
        return NULL;
    }

    BlendOutput output = {0};
    if (opacity <= 0.0f) {
        if (!copy_background(&background, &output, height, width)) {
            release_blend_inputs(&background, &foreground);
            return NULL;
        }
        release_blend_inputs(&background, &foreground);
        return (PyObject *)output.array;
    }
    if (opacity >= 1.0f && foreground.channels == 3) {
        if (!alloc_output(&background, height, width, &output)) {
            Py_XDECREF(kernel_hold);
            release_blend_inputs(&background, &foreground);
            return NULL;
        }
        npy_intp pixels = height * width;
        NPY_BEGIN_ALLOW_THREADS
        if (output.is_uint8) {
            uint8_t *out = output.u8;
            if (foreground.is_uint8) {
                const uint8_t *fg = foreground.u8;
                if (output.channels == 3) {
                    memcpy(out, fg, (size_t)pixels * 3);
                } else {
                    for (npy_intp index = 0; index < pixels; ++index) {
                        npy_intp fg_offset = index * foreground.channels;
                        npy_intp out_offset = index * output.channels;
                        out[out_offset + 0] = fg[fg_offset + 0];
                        out[out_offset + 1] = fg[fg_offset + 1];
                        out[out_offset + 2] = fg[fg_offset + 2];
                        out[out_offset + 3] = 255;
                    }
                }
            } else {
                const float *fg = foreground.f32;
                for (npy_intp index = 0; index < pixels; ++index) {
                    npy_intp fg_offset = index * foreground.channels;
                    npy_intp out_offset = index * output.channels;
                    for (int c = 0; c < 3; ++c) {
                        float value = read_channel_f32(fg, fg_offset + c);
                        write_channel_u8(out, out_offset + c, value);
                    }
                    if (output.channels == 4) {
                        write_channel_u8(out, out_offset + 3, 1.0f);
                    }
                }
            }
        } else {
            float *out = output.f32;
            if (foreground.is_uint8) {
                const uint8_t *fg = foreground.u8;
                for (npy_intp index = 0; index < pixels; ++index) {
                    npy_intp fg_offset = index * foreground.channels;
                    npy_intp out_offset = index * output.channels;
                    for (int c = 0; c < 3; ++c) {
                        float value = read_channel_u8(fg, fg_offset + c);
                        write_channel_f32(out, out_offset + c, value);
                    }
                    if (output.channels == 4) {
                        write_channel_f32(out, out_offset + 3, 1.0f);
                    }
                }
            } else {
                const float *fg = foreground.f32;
                if (output.channels == 3) {
                    memcpy(out, fg, (size_t)pixels * 3 * sizeof(float));
                } else {
                    for (npy_intp index = 0; index < pixels; ++index) {
                        npy_intp fg_offset = index * foreground.channels;
                        npy_intp out_offset = index * output.channels;
                        out[out_offset + 0] = fg[fg_offset + 0];
                        out[out_offset + 1] = fg[fg_offset + 1];
                        out[out_offset + 2] = fg[fg_offset + 2];
                        out[out_offset + 3] = 255.0f;
                    }
                }
            }
        }
        NPY_END_ALLOW_THREADS
        Py_XDECREF(kernel_hold);
        release_blend_inputs(&background, &foreground);
        return (PyObject *)output.array;
    }

    if (!alloc_output(&background, height, width, &output)) {
        Py_XDECREF(kernel_hold);
        release_blend_inputs(&background, &foreground);
        return NULL;
    }

    kernel_kind kernel = pick_kernel(kernel_name);

    npy_intp pixels = height * width;
    npy_intp index = 0;
    NPY_BEGIN_ALLOW_THREADS
#if SIMD_BLEND_MODES_X86
    const __m128 one = _mm_set1_ps(1.0f);
    const __m256 one256 = _mm256_set1_ps(1.0f);
    const __m128 opacity128 = _mm_set1_ps(opacity);
    const __m256 opacity256 = _mm256_set1_ps(opacity);
    const __m128 inv255128 = _mm_set1_ps(1.0f / 255.0f);
    const __m256 inv255256 = _mm256_set1_ps(1.0f / 255.0f);

#if defined(__AVX2__)
    if (kernel == KERNEL_AVX2) {
        const npy_intp prefetch_distance = 16;
        if (background.is_uint8) {
            if (foreground.is_uint8) {
                if (background.channels == 3 && foreground.channels == 3) {
                    index = normal_rgb_u8_avx2(background.u8, foreground.u8, output.u8,
                                               index, pixels, opacity);
                } else {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.u8 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.u8 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256i in_r_u, in_g_u, in_b_u, in_a_u;
                    __m256i layer_r_u, layer_g_u, layer_b_u, layer_a_u;
                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_u8_to_u32_avx2(
                            background.u8 + (index * background.channels),
                            &in_r_u,
                            &in_g_u,
                            &in_b_u,
                            &in_a_u
                        );
                        in_a = u32_to_unit_f32_avx2(in_a_u, inv255256);
                    } else {
                        load_rgb8_u8_to_u32_avx2_with_alpha(
                            background.u8,
                            index,
                            &in_r_u,
                            &in_g_u,
                            &in_b_u,
                            &in_a_u
                        );
                        in_a = u32_to_unit_f32_avx2(in_a_u, inv255256);
                    }
                    in_r = u32_to_unit_f32_avx2(in_r_u, inv255256);
                    in_g = u32_to_unit_f32_avx2(in_g_u, inv255256);
                    in_b = u32_to_unit_f32_avx2(in_b_u, inv255256);

                    if (foreground.channels == 4) {
                        load_rgba8_u8_to_u32_avx2(
                            foreground.u8 + (index * foreground.channels),
                            &layer_r_u,
                            &layer_g_u,
                            &layer_b_u,
                            &layer_a_u
                        );
                        layer_a = u32_to_unit_f32_avx2(layer_a_u, inv255256);
                    } else {
                        load_rgb8_u8_to_u32_avx2_with_alpha(
                            foreground.u8,
                            index,
                            &layer_r_u,
                            &layer_g_u,
                            &layer_b_u,
                            &layer_a_u
                        );
                        layer_a = u32_to_unit_f32_avx2(layer_a_u, inv255256);
                    }
                    layer_r = u32_to_unit_f32_avx2(layer_r_u, inv255256);
                    layer_g = u32_to_unit_f32_avx2(layer_g_u, inv255256);
                    layer_b = u32_to_unit_f32_avx2(layer_b_u, inv255256);
                    __m256 layer_opacity = _mm256_mul_ps(layer_a, opacity256);

                    __m256 denom = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);
                    __m256 mask = _mm256_cmp_ps(denom, _mm256_set1_ps(0.0f), _CMP_GT_OQ);

                    __m256 layer_r_opacity = _mm256_mul_ps(layer_r, layer_opacity);
                    __m256 layer_g_opacity = _mm256_mul_ps(layer_g, layer_opacity);
                    __m256 layer_b_opacity = _mm256_mul_ps(layer_b, layer_opacity);
                    __m256 inv_layer_opacity = _mm256_sub_ps(one256, layer_opacity);
                    __m256 in_a_scaled = _mm256_mul_ps(in_a, inv_layer_opacity);
                    __m256 num_r = mul_add_ps256(in_r, in_a_scaled, layer_r_opacity);
                    __m256 num_g = mul_add_ps256(in_g, in_a_scaled, layer_g_opacity);
                    __m256 num_b = mul_add_ps256(in_b, in_a_scaled, layer_b_opacity);

                    __m256 out_r = _mm256_div_ps(num_r, denom);
                    __m256 out_g = _mm256_div_ps(num_g, denom);
                    __m256 out_b = _mm256_div_ps(num_b, denom);
                    out_r = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_r, mask);
                    out_g = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_g, mask);
                    out_b = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_b, mask);

                    __m256 out_a = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);

                    if (output.channels == 4) {
                        store_rgba8_u8(&output, index, out_r, out_g, out_b, out_a);
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, out_a);
                    }
                }
                }
            } else {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.u8 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.f32 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_u8_to_unit_f32_avx2(
                            background.u8 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_u8(background.u8, background.channels, index, &in_r, &in_g, &in_b);
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm256_set1_ps(1.0f);
                    }
                    __m256 layer_opacity = _mm256_mul_ps(layer_a, opacity256);

                    __m256 denom = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);
                    __m256 mask = _mm256_cmp_ps(denom, _mm256_set1_ps(0.0f), _CMP_GT_OQ);

                    __m256 layer_r_opacity = _mm256_mul_ps(layer_r, layer_opacity);
                    __m256 layer_g_opacity = _mm256_mul_ps(layer_g, layer_opacity);
                    __m256 layer_b_opacity = _mm256_mul_ps(layer_b, layer_opacity);
                    __m256 inv_layer_opacity = _mm256_sub_ps(one256, layer_opacity);
                    __m256 in_a_scaled = _mm256_mul_ps(in_a, inv_layer_opacity);
                    __m256 num_r = mul_add_ps256(in_r, in_a_scaled, layer_r_opacity);
                    __m256 num_g = mul_add_ps256(in_g, in_a_scaled, layer_g_opacity);
                    __m256 num_b = mul_add_ps256(in_b, in_a_scaled, layer_b_opacity);

                    __m256 out_r = _mm256_div_ps(num_r, denom);
                    __m256 out_g = _mm256_div_ps(num_g, denom);
                    __m256 out_b = _mm256_div_ps(num_b, denom);
                    out_r = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_r, mask);
                    out_g = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_g, mask);
                    out_b = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_b, mask);

                    __m256 out_a = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);

                    if (output.channels == 4) {
                        store_rgba8_u8(&output, index, out_r, out_g, out_b, out_a);
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, out_a);
                    }
                }
            }
        } else {
            if (foreground.is_uint8) {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.f32 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.u8 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_u8_to_unit_f32_avx2(
                            foreground.u8 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_u8(foreground.u8, foreground.channels, index,
                                     &layer_r, &layer_g, &layer_b);
                        layer_a = _mm256_set1_ps(1.0f);
                    }
                    __m256 layer_opacity = _mm256_mul_ps(layer_a, opacity256);

                    __m256 denom = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);
                    __m256 mask = _mm256_cmp_ps(denom, _mm256_set1_ps(0.0f), _CMP_GT_OQ);

                    __m256 layer_r_opacity = _mm256_mul_ps(layer_r, layer_opacity);
                    __m256 layer_g_opacity = _mm256_mul_ps(layer_g, layer_opacity);
                    __m256 layer_b_opacity = _mm256_mul_ps(layer_b, layer_opacity);
                    __m256 inv_layer_opacity = _mm256_sub_ps(one256, layer_opacity);
                    __m256 in_a_scaled = _mm256_mul_ps(in_a, inv_layer_opacity);
                    __m256 num_r = mul_add_ps256(in_r, in_a_scaled, layer_r_opacity);
                    __m256 num_g = mul_add_ps256(in_g, in_a_scaled, layer_g_opacity);
                    __m256 num_b = mul_add_ps256(in_b, in_a_scaled, layer_b_opacity);

                    __m256 out_r = _mm256_div_ps(num_r, denom);
                    __m256 out_g = _mm256_div_ps(num_g, denom);
                    __m256 out_b = _mm256_div_ps(num_b, denom);
                    out_r = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_r, mask);
                    out_g = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_g, mask);
                    out_b = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_b, mask);

                    __m256 out_a = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);

                    if (output.channels == 4) {
                        store_rgba8_f32_from_unit_avx2(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            out_a
                        );
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, out_a);
                    }
                }
            } else if (background.channels == 3 && foreground.channels == 3 &&
                       (1.0f - opacity) + opacity == 1.0f) {
                // With opaque inputs and a unit denominator, RGB channels are independent.
                index = normal_rgb_f32_avx2(background.f32, foreground.f32, output.f32,
                                           index, pixels, opacity);
            } else {
                for (; index + 7 < pixels; index += 8) {
                    npy_intp prefetch_index = index + prefetch_distance;
                    _mm_prefetch((const char *)(background.f32 + (prefetch_index * background.channels)),
                                 _MM_HINT_T0);
                    _mm_prefetch((const char *)(foreground.f32 + (prefetch_index * foreground.channels)),
                                 _MM_HINT_T0);

                    __m256 in_r, in_g, in_b, in_a;
                    __m256 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255256,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm256_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255256,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb8_f32_to_unit_f32_avx2(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm256_set1_ps(1.0f);
                    }
                    __m256 layer_opacity = _mm256_mul_ps(layer_a, opacity256);

                    __m256 denom = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);
                    __m256 mask = _mm256_cmp_ps(denom, _mm256_set1_ps(0.0f), _CMP_GT_OQ);

                    __m256 layer_r_opacity = _mm256_mul_ps(layer_r, layer_opacity);
                    __m256 layer_g_opacity = _mm256_mul_ps(layer_g, layer_opacity);
                    __m256 layer_b_opacity = _mm256_mul_ps(layer_b, layer_opacity);
                    __m256 inv_layer_opacity = _mm256_sub_ps(one256, layer_opacity);
                    __m256 in_a_scaled = _mm256_mul_ps(in_a, inv_layer_opacity);
                    __m256 num_r = mul_add_ps256(in_r, in_a_scaled, layer_r_opacity);
                    __m256 num_g = mul_add_ps256(in_g, in_a_scaled, layer_g_opacity);
                    __m256 num_b = mul_add_ps256(in_b, in_a_scaled, layer_b_opacity);

                    __m256 out_r = _mm256_div_ps(num_r, denom);
                    __m256 out_g = _mm256_div_ps(num_g, denom);
                    __m256 out_b = _mm256_div_ps(num_b, denom);
                    out_r = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_r, mask);
                    out_g = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_g, mask);
                    out_b = _mm256_blendv_ps(_mm256_set1_ps(0.0f), out_b, mask);

                    __m256 out_a = mul_add_ps256(in_a, _mm256_sub_ps(one256, layer_opacity),
                                                 layer_opacity);

                    if (output.channels == 4) {
                        store_rgba8_f32_from_unit_avx2(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            out_a
                        );
                    } else {
                        store_rgb8(&output, index, out_r, out_g, out_b);
                        store_alpha8(&output, index, out_a);
                    }
                }
            }
        }
    }
#endif

#if defined(__SSE4_1__)
    if (kernel == KERNEL_SSE42 || kernel == KERNEL_AVX2) {
        if (background.is_uint8) {
            if (foreground.is_uint8) {
                if (background.channels == 3 && foreground.channels == 3) {
                    index = normal_rgb_u8_sse(background.u8, foreground.u8, output.u8,
                                               index, pixels, opacity);
                } else {
                for (; index + 3 < pixels; index += 4) {
                    __m128i in_r_u, in_g_u, in_b_u, in_a_u;
                    __m128i layer_r_u, layer_g_u, layer_b_u, layer_a_u;
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_u8_to_u32_sse(
                            background.u8 + (index * background.channels),
                            &in_r_u,
                            &in_g_u,
                            &in_b_u,
                            &in_a_u
                        );
                        in_a = u32_to_unit_f32_sse(in_a_u, inv255128);
                    } else {
                        load_rgb4_u8_to_u32_sse_with_alpha(
                            background.u8 + (index * background.channels),
                            &in_r_u,
                            &in_g_u,
                            &in_b_u,
                            &in_a_u
                        );
                        in_a = u32_to_unit_f32_sse(in_a_u, inv255128);
                    }
                    in_r = u32_to_unit_f32_sse(in_r_u, inv255128);
                    in_g = u32_to_unit_f32_sse(in_g_u, inv255128);
                    in_b = u32_to_unit_f32_sse(in_b_u, inv255128);

                    if (foreground.channels == 4) {
                        load_rgba4_u8_to_u32_sse(
                            foreground.u8 + (index * foreground.channels),
                            &layer_r_u,
                            &layer_g_u,
                            &layer_b_u,
                            &layer_a_u
                        );
                        layer_a = u32_to_unit_f32_sse(layer_a_u, inv255128);
                    } else {
                        load_rgb4_u8_to_u32_sse_with_alpha(
                            foreground.u8 + (index * foreground.channels),
                            &layer_r_u,
                            &layer_g_u,
                            &layer_b_u,
                            &layer_a_u
                        );
                        layer_a = u32_to_unit_f32_sse(layer_a_u, inv255128);
                    }
                    layer_r = u32_to_unit_f32_sse(layer_r_u, inv255128);
                    layer_g = u32_to_unit_f32_sse(layer_g_u, inv255128);
                    layer_b = u32_to_unit_f32_sse(layer_b_u, inv255128);
                    __m128 layer_opacity = _mm_mul_ps(layer_a, opacity128);

                    __m128 denom = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);
                    __m128 mask = _mm_cmpgt_ps(denom, _mm_set1_ps(0.0f));

                    __m128 layer_r_opacity = _mm_mul_ps(layer_r, layer_opacity);
                    __m128 layer_g_opacity = _mm_mul_ps(layer_g, layer_opacity);
                    __m128 layer_b_opacity = _mm_mul_ps(layer_b, layer_opacity);
                    __m128 inv_layer_opacity = _mm_sub_ps(one, layer_opacity);
                    __m128 in_a_scaled = _mm_mul_ps(in_a, inv_layer_opacity);
                    __m128 num_r = mul_add_ps128(in_r, in_a_scaled, layer_r_opacity);
                    __m128 num_g = mul_add_ps128(in_g, in_a_scaled, layer_g_opacity);
                    __m128 num_b = mul_add_ps128(in_b, in_a_scaled, layer_b_opacity);

                    __m128 out_r = _mm_div_ps(num_r, denom);
                    __m128 out_g = _mm_div_ps(num_g, denom);
                    __m128 out_b = _mm_div_ps(num_b, denom);
                    out_r = _mm_blendv_ps(_mm_set1_ps(0.0f), out_r, mask);
                    out_g = _mm_blendv_ps(_mm_set1_ps(0.0f), out_g, mask);
                    out_b = _mm_blendv_ps(_mm_set1_ps(0.0f), out_b, mask);

                    __m128 out_a = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);

                    if (output.channels == 4) {
                        store_rgba4_u8(&output, index, out_r, out_g, out_b, out_a);
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, out_a);
                    }
                }
                }
            } else {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_u8_to_unit_f32_sse(
                            background.u8 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_u8(background.u8, background.channels, index,
                                     &in_r, &in_g, &in_b);
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm_set1_ps(1.0f);
                    }
                    __m128 layer_opacity = _mm_mul_ps(layer_a, opacity128);

                    __m128 denom = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);
                    __m128 mask = _mm_cmpgt_ps(denom, _mm_set1_ps(0.0f));

                    __m128 layer_r_opacity = _mm_mul_ps(layer_r, layer_opacity);
                    __m128 layer_g_opacity = _mm_mul_ps(layer_g, layer_opacity);
                    __m128 layer_b_opacity = _mm_mul_ps(layer_b, layer_opacity);
                    __m128 inv_layer_opacity = _mm_sub_ps(one, layer_opacity);
                    __m128 in_a_scaled = _mm_mul_ps(in_a, inv_layer_opacity);
                    __m128 num_r = mul_add_ps128(in_r, in_a_scaled, layer_r_opacity);
                    __m128 num_g = mul_add_ps128(in_g, in_a_scaled, layer_g_opacity);
                    __m128 num_b = mul_add_ps128(in_b, in_a_scaled, layer_b_opacity);

                    __m128 out_r = _mm_div_ps(num_r, denom);
                    __m128 out_g = _mm_div_ps(num_g, denom);
                    __m128 out_b = _mm_div_ps(num_b, denom);
                    out_r = _mm_blendv_ps(_mm_set1_ps(0.0f), out_r, mask);
                    out_g = _mm_blendv_ps(_mm_set1_ps(0.0f), out_g, mask);
                    out_b = _mm_blendv_ps(_mm_set1_ps(0.0f), out_b, mask);

                    __m128 out_a = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);

                    if (output.channels == 4) {
                        store_rgba4_u8(&output, index, out_r, out_g, out_b, out_a);
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, out_a);
                    }
                }
            }
        } else {
            if (foreground.is_uint8) {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_u8_to_unit_f32_sse(
                            foreground.u8 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_u8(foreground.u8, foreground.channels, index,
                                     &layer_r, &layer_g, &layer_b);
                        layer_a = _mm_set1_ps(1.0f);
                    }
                    __m128 layer_opacity = _mm_mul_ps(layer_a, opacity128);

                    __m128 denom = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);
                    __m128 mask = _mm_cmpgt_ps(denom, _mm_set1_ps(0.0f));

                    __m128 layer_r_opacity = _mm_mul_ps(layer_r, layer_opacity);
                    __m128 layer_g_opacity = _mm_mul_ps(layer_g, layer_opacity);
                    __m128 layer_b_opacity = _mm_mul_ps(layer_b, layer_opacity);
                    __m128 inv_layer_opacity = _mm_sub_ps(one, layer_opacity);
                    __m128 in_a_scaled = _mm_mul_ps(in_a, inv_layer_opacity);
                    __m128 num_r = mul_add_ps128(in_r, in_a_scaled, layer_r_opacity);
                    __m128 num_g = mul_add_ps128(in_g, in_a_scaled, layer_g_opacity);
                    __m128 num_b = mul_add_ps128(in_b, in_a_scaled, layer_b_opacity);

                    __m128 out_r = _mm_div_ps(num_r, denom);
                    __m128 out_g = _mm_div_ps(num_g, denom);
                    __m128 out_b = _mm_div_ps(num_b, denom);
                    out_r = _mm_blendv_ps(_mm_set1_ps(0.0f), out_r, mask);
                    out_g = _mm_blendv_ps(_mm_set1_ps(0.0f), out_g, mask);
                    out_b = _mm_blendv_ps(_mm_set1_ps(0.0f), out_b, mask);

                    __m128 out_a = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);

                    if (output.channels == 4) {
                        store_rgba4_f32_from_unit_sse(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            out_a
                        );
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, out_a);
                    }
                }
            } else if (background.channels == 3 && foreground.channels == 3 &&
                       (1.0f - opacity) + opacity == 1.0f) {
                // With opaque inputs and a unit denominator, RGB channels are independent.
                index = normal_rgb_f32_sse(background.f32, foreground.f32, output.f32,
                                           index, pixels, opacity);
            } else {
                for (; index + 3 < pixels; index += 4) {
                    __m128 in_r, in_g, in_b, in_a;
                    __m128 layer_r, layer_g, layer_b, layer_a;
                    if (background.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b,
                            &in_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            background.f32 + (index * background.channels),
                            inv255128,
                            &in_r,
                            &in_g,
                            &in_b
                        );
                        in_a = _mm_set1_ps(1.0f);
                    }

                    if (foreground.channels == 4) {
                        load_rgba4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b,
                            &layer_a
                        );
                    } else {
                        load_rgb4_f32_to_unit_f32_sse(
                            foreground.f32 + (index * foreground.channels),
                            inv255128,
                            &layer_r,
                            &layer_g,
                            &layer_b
                        );
                        layer_a = _mm_set1_ps(1.0f);
                    }
                    __m128 layer_opacity = _mm_mul_ps(layer_a, opacity128);

                    __m128 denom = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);
                    __m128 mask = _mm_cmpgt_ps(denom, _mm_set1_ps(0.0f));

                    __m128 layer_r_opacity = _mm_mul_ps(layer_r, layer_opacity);
                    __m128 layer_g_opacity = _mm_mul_ps(layer_g, layer_opacity);
                    __m128 layer_b_opacity = _mm_mul_ps(layer_b, layer_opacity);
                    __m128 inv_layer_opacity = _mm_sub_ps(one, layer_opacity);
                    __m128 in_a_scaled = _mm_mul_ps(in_a, inv_layer_opacity);
                    __m128 num_r = mul_add_ps128(in_r, in_a_scaled, layer_r_opacity);
                    __m128 num_g = mul_add_ps128(in_g, in_a_scaled, layer_g_opacity);
                    __m128 num_b = mul_add_ps128(in_b, in_a_scaled, layer_b_opacity);

                    __m128 out_r = _mm_div_ps(num_r, denom);
                    __m128 out_g = _mm_div_ps(num_g, denom);
                    __m128 out_b = _mm_div_ps(num_b, denom);
                    out_r = _mm_blendv_ps(_mm_set1_ps(0.0f), out_r, mask);
                    out_g = _mm_blendv_ps(_mm_set1_ps(0.0f), out_g, mask);
                    out_b = _mm_blendv_ps(_mm_set1_ps(0.0f), out_b, mask);

                    __m128 out_a = mul_add_ps128(in_a, _mm_sub_ps(one, layer_opacity), layer_opacity);

                    if (output.channels == 4) {
                        store_rgba4_f32_from_unit_sse(
                            output.f32 + (index * output.channels),
                            out_r,
                            out_g,
                            out_b,
                            out_a
                        );
                    } else {
                        store_rgb4(&output, index, out_r, out_g, out_b);
                        store_alpha4(&output, index, out_a);
                    }
                }
            }
        }
    }
#endif
#endif

    if (background.is_uint8) {
        const uint8_t *bg = background.u8;
        uint8_t *out = output.u8;
        if (foreground.is_uint8) {
            const uint8_t *fg = foreground.u8;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_u8(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_u8(fg, fg_offset + 3);
                }

                float layer_opacity = layer_a * opacity;
                float denom = layer_opacity + in_a * (1.0f - layer_opacity);
                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_u8(bg, bg_offset + c);
                    float layer_c = read_channel_u8(fg, fg_offset + c);
                    float out_c = 0.0f;
                    if (denom > 0.0f) {
                        out_c = (layer_c * layer_opacity +
                                 in_c * in_a * (1.0f - layer_opacity)) / denom;
                    }
                    write_channel_u8(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    float out_a = layer_opacity + in_a * (1.0f - layer_opacity);
                    write_channel_u8(out, bg_offset + 3, out_a);
                }
            }
        } else {
            const float *fg = foreground.f32;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_u8(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_f32(fg, fg_offset + 3);
                }

                float layer_opacity = layer_a * opacity;
                float denom = layer_opacity + in_a * (1.0f - layer_opacity);
                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_u8(bg, bg_offset + c);
                    float layer_c = read_channel_f32(fg, fg_offset + c);
                    float out_c = 0.0f;
                    if (denom > 0.0f) {
                        out_c = (layer_c * layer_opacity +
                                 in_c * in_a * (1.0f - layer_opacity)) / denom;
                    }
                    write_channel_u8(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    float out_a = layer_opacity + in_a * (1.0f - layer_opacity);
                    write_channel_u8(out, bg_offset + 3, out_a);
                }
            }
        }
    } else {
        const float *bg = background.f32;
        float *out = output.f32;
        if (foreground.is_uint8) {
            const uint8_t *fg = foreground.u8;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_f32(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_u8(fg, fg_offset + 3);
                }

                float layer_opacity = layer_a * opacity;
                float denom = layer_opacity + in_a * (1.0f - layer_opacity);
                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_f32(bg, bg_offset + c);
                    float layer_c = read_channel_u8(fg, fg_offset + c);
                    float out_c = 0.0f;
                    if (denom > 0.0f) {
                        out_c = (layer_c * layer_opacity +
                                 in_c * in_a * (1.0f - layer_opacity)) / denom;
                    }
                    write_channel_f32(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    float out_a = layer_opacity + in_a * (1.0f - layer_opacity);
                    write_channel_f32(out, bg_offset + 3, out_a);
                }
            }
        } else {
            const float *fg = foreground.f32;
            for (; index < pixels; ++index) {
                npy_intp bg_offset = index * background.channels;
                npy_intp fg_offset = index * foreground.channels;

                float in_a = 1.0f;
                float layer_a = 1.0f;

                if (background.channels == 4) {
                    in_a = read_channel_f32(bg, bg_offset + 3);
                }
                if (foreground.channels == 4) {
                    layer_a = read_channel_f32(fg, fg_offset + 3);
                }

                float layer_opacity = layer_a * opacity;
                float denom = layer_opacity + in_a * (1.0f - layer_opacity);
                for (int c = 0; c < 3; ++c) {
                    float in_c = read_channel_f32(bg, bg_offset + c);
                    float layer_c = read_channel_f32(fg, fg_offset + c);
                    float out_c = 0.0f;
                    if (denom > 0.0f) {
                        out_c = (layer_c * layer_opacity +
                                 in_c * in_a * (1.0f - layer_opacity)) / denom;
                    }
                    write_channel_f32(out, bg_offset + c, out_c);
                }

                if (background.channels == 4) {
                    float out_a = layer_opacity + in_a * (1.0f - layer_opacity);
                    write_channel_f32(out, bg_offset + 3, out_a);
                }
            }
        }
    }
    NPY_END_ALLOW_THREADS
    Py_XDECREF(kernel_hold);
    release_blend_inputs(&background, &foreground);
    return (PyObject *)output.array;
}

typedef struct {
    float r;
    float g;
    float b;
} rgb_triplet;

typedef struct {
    float h;
    float s;
    float v;
} hsv_triplet;

typedef struct {
    float h;
    float s;
    float l;
} hsl_triplet;

typedef struct {
    float l;
    float a;
    float b;
} lab_triplet;

typedef struct {
    float l;
    float c;
    float h;
} lch_triplet;

typedef rgb_triplet (*blend_rgb_comp_fn)(rgb_triplet bg, rgb_triplet fg);

#if SIMD_BLEND_MODES_X86
typedef void (*blend_rgb_comp_fn128)(__m128 bg_r, __m128 bg_g, __m128 bg_b,
                                     __m128 fg_r, __m128 fg_g, __m128 fg_b,
                                     __m128 *out_r, __m128 *out_g, __m128 *out_b);
typedef void (*blend_rgb_comp_fn256)(__m256 bg_r, __m256 bg_g, __m256 bg_b,
                                     __m256 fg_r, __m256 fg_g, __m256 fg_b,
                                     __m256 *out_r, __m256 *out_g, __m256 *out_b);
#else
typedef void *blend_rgb_comp_fn128;
typedef void *blend_rgb_comp_fn256;
#endif

#if SIMD_BLEND_MODES_X86
#define SIMD_BLEND_MODES_RGB_SIMD_ARGS(comp_sse, comp_avx) (comp_sse), (comp_avx)
#else
#define SIMD_BLEND_MODES_RGB_SIMD_ARGS(comp_sse, comp_avx) NULL, NULL
#endif

static inline float rgb_max3(float a, float b, float c)
{
    return fmaxf(a, fmaxf(b, c));
}

static inline float rgb_min3(float a, float b, float c)
{
    return fminf(a, fminf(b, c));
}

static inline hsv_triplet rgb_to_hsv_triplet(rgb_triplet rgb)
{
    float max_channel = rgb_max3(rgb.r, rgb.g, rgb.b);
    float min_channel = rgb_min3(rgb.r, rgb.g, rgb.b);
    float chroma = max_channel - min_channel;
    float hue = 0.0f;
    float saturation = 0.0f;

    if (chroma != 0.0f) {
        if (max_channel == rgb.r) {
            hue = fmodf((rgb.g - rgb.b) / chroma, 6.0f);
        }
        if (max_channel == rgb.g) {
            hue = ((rgb.b - rgb.r) / chroma) + 2.0f;
        }
        if (max_channel == rgb.b) {
            hue = ((rgb.r - rgb.g) / chroma) + 4.0f;
        }
        hue /= 6.0f;
        if (hue < 0.0f) {
            hue += 1.0f;
        }
    }

    if (max_channel != 0.0f) {
        saturation = chroma / max_channel;
    }

    hsv_triplet hsv = {hue, saturation, max_channel};
    return hsv;
}

static inline rgb_triplet hsv_to_rgb_triplet(hsv_triplet hsv)
{
    float hue = fmodf(hsv.h, 1.0f);
    if (hue < 0.0f) {
        hue += 1.0f;
    }
    hue *= 6.0f;

    float saturation = clamp01(hsv.s);
    float value = clamp01(hsv.v);
    float chroma = value * saturation;
    float x_value = chroma * (1.0f - fabsf(fmodf(hue, 2.0f) - 1.0f));
    float match = value - chroma;
    rgb_triplet rgb = {0.0f, 0.0f, 0.0f};

    if (hue < 1.0f) {
        rgb.r = chroma;
        rgb.g = x_value;
    } else if (hue < 2.0f) {
        rgb.r = x_value;
        rgb.g = chroma;
    } else if (hue < 3.0f) {
        rgb.g = chroma;
        rgb.b = x_value;
    } else if (hue < 4.0f) {
        rgb.g = x_value;
        rgb.b = chroma;
    } else if (hue < 5.0f) {
        rgb.r = x_value;
        rgb.b = chroma;
    } else {
        rgb.r = chroma;
        rgb.b = x_value;
    }

    rgb.r += match;
    rgb.g += match;
    rgb.b += match;
    return rgb;
}

static inline hsl_triplet rgb_to_hsl_triplet(rgb_triplet rgb)
{
    float max_channel = rgb_max3(rgb.r, rgb.g, rgb.b);
    float min_channel = rgb_min3(rgb.r, rgb.g, rgb.b);
    float lightness = (max_channel + min_channel) * 0.5f;
    float chroma = max_channel - min_channel;
    float saturation = 0.0f;
    hsv_triplet hsv = rgb_to_hsv_triplet(rgb);

    if (chroma != 0.0f) {
        saturation = chroma / (1.0f - fabsf(2.0f * lightness - 1.0f));
    }

    hsl_triplet hsl = {hsv.h, saturation, lightness};
    return hsl;
}

static inline rgb_triplet hsl_to_rgb_triplet(hsl_triplet hsl)
{
    float saturation = clamp01(hsl.s);
    float lightness = clamp01(hsl.l);
    float chroma = (1.0f - fabsf(2.0f * lightness - 1.0f)) * saturation;
    float value = lightness + chroma * 0.5f;
    float hsv_saturation = value == 0.0f ? 0.0f : chroma / value;
    hsv_triplet hsv = {hsl.h, hsv_saturation, value};
    return hsv_to_rgb_triplet(hsv);
}

static inline float srgb_to_linear_unit(float value)
{
    if (value <= 0.04045f) {
        return value / 12.92f;
    }
    return powf((value + 0.055f) / 1.055f, 2.4f);
}

static inline float linear_to_srgb_unit(float value)
{
    value = clamp01(value);
    if (value <= 0.0031308f) {
        return value * 12.92f;
    }
    return 1.055f * powf(value, 1.0f / 2.4f) - 0.055f;
}

static inline float xyz_to_lab_component(float value)
{
    const float epsilon = 216.0f / 24389.0f;
    const float kappa = 24389.0f / 27.0f;
    if (value > epsilon) {
        return cbrtf(value);
    }
    return (kappa * value + 16.0f) / 116.0f;
}

static inline float lab_to_xyz_component(float value)
{
    const float epsilon = 216.0f / 24389.0f;
    const float kappa = 24389.0f / 27.0f;
    float value_cubed = value * value * value;
    if (value_cubed > epsilon) {
        return value_cubed;
    }
    return (116.0f * value - 16.0f) / kappa;
}

static inline lab_triplet rgb_to_lab_triplet(rgb_triplet rgb)
{
    float red = srgb_to_linear_unit(rgb.r);
    float green = srgb_to_linear_unit(rgb.g);
    float blue = srgb_to_linear_unit(rgb.b);

    float x = red * 0.4124564f + green * 0.3575761f + blue * 0.1804375f;
    float y = red * 0.2126729f + green * 0.7151522f + blue * 0.0721750f;
    float z = red * 0.0193339f + green * 0.1191920f + blue * 0.9503041f;

    float fx = xyz_to_lab_component(x / 0.95047f);
    float fy = xyz_to_lab_component(y);
    float fz = xyz_to_lab_component(z / 1.08883f);

    lab_triplet lab = {
        116.0f * fy - 16.0f,
        500.0f * (fx - fy),
        200.0f * (fy - fz),
    };
    return lab;
}

static inline rgb_triplet lab_to_rgb_triplet(lab_triplet lab)
{
    float fy = (lab.l + 16.0f) / 116.0f;
    float fx = fy + lab.a / 500.0f;
    float fz = fy - lab.b / 200.0f;

    float x = 0.95047f * lab_to_xyz_component(fx);
    float y = lab_to_xyz_component(fy);
    float z = 1.08883f * lab_to_xyz_component(fz);

    float red = x * 3.2404542f + y * -1.5371385f + z * -0.4985314f;
    float green = x * -0.9692660f + y * 1.8760108f + z * 0.0415560f;
    float blue = x * 0.0556434f + y * -0.2040259f + z * 1.0572252f;

    rgb_triplet rgb = {
        linear_to_srgb_unit(red),
        linear_to_srgb_unit(green),
        linear_to_srgb_unit(blue),
    };
    return rgb;
}

static inline lch_triplet lab_to_lch_triplet(lab_triplet lab)
{
    lch_triplet lch = {
        lab.l,
        hypotf(lab.a, lab.b),
        atan2f(lab.b, lab.a),
    };
    return lch;
}

static inline lab_triplet lch_to_lab_triplet(lch_triplet lch)
{
    lab_triplet lab = {
        lch.l,
        lch.c * cosf(lch.h),
        lch.c * sinf(lch.h),
    };
    return lab;
}

static inline rgb_triplet lch_blend_triplet(rgb_triplet bg, rgb_triplet fg,
                                            int use_l, int use_c, int use_h)
{
    lab_triplet bg_lab = rgb_to_lab_triplet(bg);
    lab_triplet fg_lab = rgb_to_lab_triplet(fg);
    float bg_chroma = hypotf(bg_lab.a, bg_lab.b);
    float fg_chroma = hypotf(fg_lab.a, fg_lab.b);
    lab_triplet out_lab = bg_lab;

    if (use_l) {
        out_lab.l = fg_lab.l;
    }
    if (use_c && use_h) {
        out_lab.a = fg_lab.a;
        out_lab.b = fg_lab.b;
    } else if (use_c) {
        if (bg_chroma > 0.0f) {
            float scale = fg_chroma / bg_chroma;
            out_lab.a = bg_lab.a * scale;
            out_lab.b = bg_lab.b * scale;
        } else {
            out_lab.a = fg_chroma;
            out_lab.b = 0.0f;
        }
    } else if (use_h && fg_chroma > 0.0f) {
        float scale = bg_chroma / fg_chroma;
        out_lab.a = fg_lab.a * scale;
        out_lab.b = fg_lab.b * scale;
    }

    return lab_to_rgb_triplet(out_lab);
}

static inline float vivid_light_channel(float bg, float fg)
{
    if (fg < 0.5f) {
        float burn_layer = 2.0f * fg;
        if (burn_layer == 0.0f) {
            return bg == 1.0f ? 1.0f : 0.0f;
        }
        return 1.0f - fminf(1.0f, (1.0f - bg) / burn_layer);
    }

    float dodge_layer = 2.0f * (fg - 0.5f);
    if (dodge_layer == 1.0f) {
        return 1.0f;
    }
    return fminf(1.0f, bg / (1.0f - dodge_layer));
}

#if SIMD_BLEND_MODES_X86
static inline void apply_rgb_comp_ps128(__m128 bg_r, __m128 bg_g, __m128 bg_b,
                                        __m128 fg_r, __m128 fg_g, __m128 fg_b,
                                        __m128 *out_r, __m128 *out_g, __m128 *out_b,
                                        blend_rgb_comp_fn comp)
{
    float br[4], bgc[4], bb[4], fr[4], fg[4], fb[4];
    float rr[4], rg[4], rb[4];
    _mm_storeu_ps(br, bg_r);
    _mm_storeu_ps(bgc, bg_g);
    _mm_storeu_ps(bb, bg_b);
    _mm_storeu_ps(fr, fg_r);
    _mm_storeu_ps(fg, fg_g);
    _mm_storeu_ps(fb, fg_b);

    for (int i = 0; i < 4; ++i) {
        rgb_triplet bg = {br[i], bgc[i], bb[i]};
        rgb_triplet layer = {fr[i], fg[i], fb[i]};
        rgb_triplet out = comp(bg, layer);
        rr[i] = out.r;
        rg[i] = out.g;
        rb[i] = out.b;
    }

    *out_r = _mm_loadu_ps(rr);
    *out_g = _mm_loadu_ps(rg);
    *out_b = _mm_loadu_ps(rb);
}

static inline void apply_rgb_comp_ps256(__m256 bg_r, __m256 bg_g, __m256 bg_b,
                                        __m256 fg_r, __m256 fg_g, __m256 fg_b,
                                        __m256 *out_r, __m256 *out_g, __m256 *out_b,
                                        blend_rgb_comp_fn comp)
{
    float br[8], bgc[8], bb[8], fr[8], fg[8], fb[8];
    float rr[8], rg[8], rb[8];
    _mm256_storeu_ps(br, bg_r);
    _mm256_storeu_ps(bgc, bg_g);
    _mm256_storeu_ps(bb, bg_b);
    _mm256_storeu_ps(fr, fg_r);
    _mm256_storeu_ps(fg, fg_g);
    _mm256_storeu_ps(fb, fg_b);

    for (int i = 0; i < 8; ++i) {
        rgb_triplet bg = {br[i], bgc[i], bb[i]};
        rgb_triplet layer = {fr[i], fg[i], fb[i]};
        rgb_triplet out = comp(bg, layer);
        rr[i] = out.r;
        rg[i] = out.g;
        rb[i] = out.b;
    }

    *out_r = _mm256_loadu_ps(rr);
    *out_g = _mm256_loadu_ps(rg);
    *out_b = _mm256_loadu_ps(rb);
}

static inline __m128 select_ps128(__m128 mask, __m128 if_true, __m128 if_false)
{
    return _mm_blendv_ps(if_false, if_true, mask);
}

static inline __m256 select_ps256(__m256 mask, __m256 if_true, __m256 if_false)
{
    return _mm256_blendv_ps(if_false, if_true, mask);
}

static inline __m128 floor_ps128(__m128 value)
{
    return _mm_floor_ps(value);
}

static inline __m256 floor_ps256(__m256 value)
{
    return _mm256_floor_ps(value);
}

static inline __m128 mod6_ps128(__m128 value)
{
    __m128 six = _mm_set1_ps(6.0f);
    return _mm_sub_ps(value, _mm_mul_ps(floor_ps128(_mm_div_ps(value, six)), six));
}

static inline __m256 mod6_ps256(__m256 value)
{
    __m256 six = _mm256_set1_ps(6.0f);
    return _mm256_sub_ps(value,
                         _mm256_mul_ps(floor_ps256(_mm256_div_ps(value, six)), six));
}

static inline void rgb_to_hsv_ps128(__m128 r, __m128 g, __m128 b,
                                    __m128 *h, __m128 *s, __m128 *v)
{
    __m128 zero = _mm_set1_ps(0.0f);
    __m128 one = _mm_set1_ps(1.0f);
    __m128 max_c = _mm_max_ps(r, _mm_max_ps(g, b));
    __m128 min_c = _mm_min_ps(r, _mm_min_ps(g, b));
    __m128 chroma = _mm_sub_ps(max_c, min_c);
    __m128 chroma_nonzero = _mm_cmpneq_ps(chroma, zero);

    __m128 red_hue = mod6_ps128(_mm_div_ps(_mm_sub_ps(g, b), chroma));
    __m128 green_hue = _mm_add_ps(_mm_div_ps(_mm_sub_ps(b, r), chroma),
                                  _mm_set1_ps(2.0f));
    __m128 blue_hue = _mm_add_ps(_mm_div_ps(_mm_sub_ps(r, g), chroma),
                                 _mm_set1_ps(4.0f));
    __m128 hue = zero;
    hue = select_ps128(_mm_and_ps(_mm_cmpeq_ps(max_c, r), chroma_nonzero), red_hue, hue);
    hue = select_ps128(_mm_and_ps(_mm_cmpeq_ps(max_c, g), chroma_nonzero), green_hue, hue);
    hue = select_ps128(_mm_and_ps(_mm_cmpeq_ps(max_c, b), chroma_nonzero), blue_hue, hue);
    hue = _mm_div_ps(hue, _mm_set1_ps(6.0f));

    __m128 value_nonzero = _mm_cmpneq_ps(max_c, zero);
    __m128 sat = select_ps128(value_nonzero, _mm_div_ps(chroma, max_c), zero);
    *h = hue;
    *s = sat;
    *v = max_c;
    (void)one;
}

static inline void rgb_to_hsv_ps256(__m256 r, __m256 g, __m256 b,
                                    __m256 *h, __m256 *s, __m256 *v)
{
    __m256 zero = _mm256_set1_ps(0.0f);
    __m256 max_c = _mm256_max_ps(r, _mm256_max_ps(g, b));
    __m256 min_c = _mm256_min_ps(r, _mm256_min_ps(g, b));
    __m256 chroma = _mm256_sub_ps(max_c, min_c);
    __m256 chroma_nonzero = _mm256_cmp_ps(chroma, zero, _CMP_NEQ_OQ);

    __m256 red_hue = mod6_ps256(_mm256_div_ps(_mm256_sub_ps(g, b), chroma));
    __m256 green_hue = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(b, r), chroma),
                                     _mm256_set1_ps(2.0f));
    __m256 blue_hue = _mm256_add_ps(_mm256_div_ps(_mm256_sub_ps(r, g), chroma),
                                    _mm256_set1_ps(4.0f));
    __m256 hue = zero;
    hue = select_ps256(_mm256_and_ps(_mm256_cmp_ps(max_c, r, _CMP_EQ_OQ), chroma_nonzero),
                       red_hue, hue);
    hue = select_ps256(_mm256_and_ps(_mm256_cmp_ps(max_c, g, _CMP_EQ_OQ), chroma_nonzero),
                       green_hue, hue);
    hue = select_ps256(_mm256_and_ps(_mm256_cmp_ps(max_c, b, _CMP_EQ_OQ), chroma_nonzero),
                       blue_hue, hue);
    hue = _mm256_div_ps(hue, _mm256_set1_ps(6.0f));

    __m256 value_nonzero = _mm256_cmp_ps(max_c, zero, _CMP_NEQ_OQ);
    __m256 sat = select_ps256(value_nonzero, _mm256_div_ps(chroma, max_c), zero);
    *h = hue;
    *s = sat;
    *v = max_c;
}

static inline void hsv_to_rgb_ps128(__m128 h, __m128 s, __m128 v,
                                    __m128 *r, __m128 *g, __m128 *b)
{
    __m128 zero = _mm_set1_ps(0.0f);
    __m128 one = _mm_set1_ps(1.0f);
    __m128 hue = _mm_mul_ps(_mm_sub_ps(h, floor_ps128(h)), _mm_set1_ps(6.0f));
    __m128 saturation = clamp01_ps128(s);
    __m128 value = clamp01_ps128(v);
    __m128 chroma = _mm_mul_ps(value, saturation);
    __m128 hue_mod2 = _mm_sub_ps(hue, _mm_mul_ps(floor_ps128(_mm_mul_ps(hue,
                                      _mm_set1_ps(0.5f))), _mm_set1_ps(2.0f)));
    __m128 x_value = _mm_mul_ps(chroma, _mm_sub_ps(one,
                                  _mm_andnot_ps(_mm_set1_ps(-0.0f),
                                                _mm_sub_ps(hue_mod2, one))));
    __m128 match = _mm_sub_ps(value, chroma);
    __m128 rp = zero;
    __m128 gp = zero;
    __m128 bp = zero;
    __m128 h1 = _mm_cmplt_ps(hue, _mm_set1_ps(1.0f));
    __m128 h2 = _mm_and_ps(_mm_cmpge_ps(hue, _mm_set1_ps(1.0f)),
                           _mm_cmplt_ps(hue, _mm_set1_ps(2.0f)));
    __m128 h3 = _mm_and_ps(_mm_cmpge_ps(hue, _mm_set1_ps(2.0f)),
                           _mm_cmplt_ps(hue, _mm_set1_ps(3.0f)));
    __m128 h4 = _mm_and_ps(_mm_cmpge_ps(hue, _mm_set1_ps(3.0f)),
                           _mm_cmplt_ps(hue, _mm_set1_ps(4.0f)));
    __m128 h5 = _mm_and_ps(_mm_cmpge_ps(hue, _mm_set1_ps(4.0f)),
                           _mm_cmplt_ps(hue, _mm_set1_ps(5.0f)));
    __m128 h6 = _mm_cmpge_ps(hue, _mm_set1_ps(5.0f));
    rp = select_ps128(h1, chroma, rp);
    gp = select_ps128(h1, x_value, gp);
    rp = select_ps128(h2, x_value, rp);
    gp = select_ps128(h2, chroma, gp);
    gp = select_ps128(h3, chroma, gp);
    bp = select_ps128(h3, x_value, bp);
    gp = select_ps128(h4, x_value, gp);
    bp = select_ps128(h4, chroma, bp);
    rp = select_ps128(h5, x_value, rp);
    bp = select_ps128(h5, chroma, bp);
    rp = select_ps128(h6, chroma, rp);
    bp = select_ps128(h6, x_value, bp);
    *r = _mm_add_ps(rp, match);
    *g = _mm_add_ps(gp, match);
    *b = _mm_add_ps(bp, match);
}

static inline void hsv_to_rgb_ps256(__m256 h, __m256 s, __m256 v,
                                    __m256 *r, __m256 *g, __m256 *b)
{
    __m256 zero = _mm256_set1_ps(0.0f);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 hue = _mm256_mul_ps(_mm256_sub_ps(h, floor_ps256(h)), _mm256_set1_ps(6.0f));
    __m256 saturation = clamp01_ps(s);
    __m256 value = clamp01_ps(v);
    __m256 chroma = _mm256_mul_ps(value, saturation);
    __m256 hue_mod2 = _mm256_sub_ps(hue, _mm256_mul_ps(floor_ps256(_mm256_mul_ps(hue,
                                       _mm256_set1_ps(0.5f))), _mm256_set1_ps(2.0f)));
    __m256 x_value = _mm256_mul_ps(chroma, _mm256_sub_ps(one,
                                   _mm256_andnot_ps(_mm256_set1_ps(-0.0f),
                                                    _mm256_sub_ps(hue_mod2, one))));
    __m256 match = _mm256_sub_ps(value, chroma);
    __m256 rp = zero;
    __m256 gp = zero;
    __m256 bp = zero;
    __m256 h1 = _mm256_cmp_ps(hue, _mm256_set1_ps(1.0f), _CMP_LT_OQ);
    __m256 h2 = _mm256_and_ps(_mm256_cmp_ps(hue, _mm256_set1_ps(1.0f), _CMP_GE_OQ),
                              _mm256_cmp_ps(hue, _mm256_set1_ps(2.0f), _CMP_LT_OQ));
    __m256 h3 = _mm256_and_ps(_mm256_cmp_ps(hue, _mm256_set1_ps(2.0f), _CMP_GE_OQ),
                              _mm256_cmp_ps(hue, _mm256_set1_ps(3.0f), _CMP_LT_OQ));
    __m256 h4 = _mm256_and_ps(_mm256_cmp_ps(hue, _mm256_set1_ps(3.0f), _CMP_GE_OQ),
                              _mm256_cmp_ps(hue, _mm256_set1_ps(4.0f), _CMP_LT_OQ));
    __m256 h5 = _mm256_and_ps(_mm256_cmp_ps(hue, _mm256_set1_ps(4.0f), _CMP_GE_OQ),
                              _mm256_cmp_ps(hue, _mm256_set1_ps(5.0f), _CMP_LT_OQ));
    __m256 h6 = _mm256_cmp_ps(hue, _mm256_set1_ps(5.0f), _CMP_GE_OQ);
    rp = select_ps256(h1, chroma, rp);
    gp = select_ps256(h1, x_value, gp);
    rp = select_ps256(h2, x_value, rp);
    gp = select_ps256(h2, chroma, gp);
    gp = select_ps256(h3, chroma, gp);
    bp = select_ps256(h3, x_value, bp);
    gp = select_ps256(h4, x_value, gp);
    bp = select_ps256(h4, chroma, bp);
    rp = select_ps256(h5, x_value, rp);
    bp = select_ps256(h5, chroma, bp);
    rp = select_ps256(h6, chroma, rp);
    bp = select_ps256(h6, x_value, bp);
    *r = _mm256_add_ps(rp, match);
    *g = _mm256_add_ps(gp, match);
    *b = _mm256_add_ps(bp, match);
}

static inline void rgb_to_hsl_ps128(__m128 r, __m128 g, __m128 b,
                                    __m128 *h, __m128 *s, __m128 *l)
{
    __m128 max_c = _mm_max_ps(r, _mm_max_ps(g, b));
    __m128 min_c = _mm_min_ps(r, _mm_min_ps(g, b));
    __m128 chroma = _mm_sub_ps(max_c, min_c);
    __m128 lightness = _mm_mul_ps(_mm_add_ps(max_c, min_c), _mm_set1_ps(0.5f));
    __m128 hue, hsv_s, hsv_v;
    rgb_to_hsv_ps128(r, g, b, &hue, &hsv_s, &hsv_v);
    __m128 denom = _mm_sub_ps(_mm_set1_ps(1.0f),
                              _mm_andnot_ps(_mm_set1_ps(-0.0f),
                                            _mm_sub_ps(_mm_add_ps(lightness, lightness),
                                                       _mm_set1_ps(1.0f))));
    __m128 sat = select_ps128(_mm_cmpneq_ps(chroma, _mm_set1_ps(0.0f)),
                              _mm_div_ps(chroma, denom), _mm_set1_ps(0.0f));
    *h = hue;
    *s = sat;
    *l = lightness;
}

static inline void rgb_to_hsl_ps256(__m256 r, __m256 g, __m256 b,
                                    __m256 *h, __m256 *s, __m256 *l)
{
    __m256 max_c = _mm256_max_ps(r, _mm256_max_ps(g, b));
    __m256 min_c = _mm256_min_ps(r, _mm256_min_ps(g, b));
    __m256 chroma = _mm256_sub_ps(max_c, min_c);
    __m256 lightness = _mm256_mul_ps(_mm256_add_ps(max_c, min_c), _mm256_set1_ps(0.5f));
    __m256 hue, hsv_s, hsv_v;
    rgb_to_hsv_ps256(r, g, b, &hue, &hsv_s, &hsv_v);
    __m256 denom = _mm256_sub_ps(_mm256_set1_ps(1.0f),
                                 _mm256_andnot_ps(_mm256_set1_ps(-0.0f),
                                                  _mm256_sub_ps(_mm256_add_ps(lightness, lightness),
                                                                _mm256_set1_ps(1.0f))));
    __m256 sat = select_ps256(_mm256_cmp_ps(chroma, _mm256_set1_ps(0.0f), _CMP_NEQ_OQ),
                              _mm256_div_ps(chroma, denom), _mm256_set1_ps(0.0f));
    *h = hue;
    *s = sat;
    *l = lightness;
}

static inline void hsl_to_rgb_ps128(__m128 h, __m128 s, __m128 l,
                                    __m128 *r, __m128 *g, __m128 *b)
{
    __m128 saturation = clamp01_ps128(s);
    __m128 lightness = clamp01_ps128(l);
    __m128 chroma = _mm_mul_ps(
        _mm_sub_ps(_mm_set1_ps(1.0f), _mm_andnot_ps(_mm_set1_ps(-0.0f),
                   _mm_sub_ps(_mm_add_ps(lightness, lightness), _mm_set1_ps(1.0f)))),
        saturation
    );
    __m128 value = _mm_add_ps(lightness, _mm_mul_ps(chroma, _mm_set1_ps(0.5f)));
    __m128 hsv_s = select_ps128(_mm_cmpneq_ps(value, _mm_set1_ps(0.0f)),
                                _mm_div_ps(chroma, value), _mm_set1_ps(0.0f));
    hsv_to_rgb_ps128(h, hsv_s, value, r, g, b);
}

static inline void hsl_to_rgb_ps256(__m256 h, __m256 s, __m256 l,
                                    __m256 *r, __m256 *g, __m256 *b)
{
    __m256 saturation = clamp01_ps(s);
    __m256 lightness = clamp01_ps(l);
    __m256 chroma = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_andnot_ps(_mm256_set1_ps(-0.0f),
                     _mm256_sub_ps(_mm256_add_ps(lightness, lightness),
                                   _mm256_set1_ps(1.0f)))),
        saturation
    );
    __m256 value = _mm256_add_ps(lightness, _mm256_mul_ps(chroma, _mm256_set1_ps(0.5f)));
    __m256 hsv_s = select_ps256(_mm256_cmp_ps(value, _mm256_set1_ps(0.0f), _CMP_NEQ_OQ),
                                _mm256_div_ps(chroma, value), _mm256_set1_ps(0.0f));
    hsv_to_rgb_ps256(h, hsv_s, value, r, g, b);
}

static inline __m128 pow_2_4_approx_ps128(__m128 value)
{
    __m128 x = clamp01_ps128(value);
    __m128 result = _mm_set1_ps(0.19793557156307165f);
    result = mul_add_ps128(result, x, _mm_set1_ps(-0.82618495954554561f));
    result = mul_add_ps128(result, x, _mm_set1_ps(1.4707482247061447f));
    result = mul_add_ps128(result, x, _mm_set1_ps(-1.531951986866908f));
    result = mul_add_ps128(result, x, _mm_set1_ps(1.3616148662343013f));
    result = mul_add_ps128(result, x, _mm_set1_ps(0.33415980439850684f));
    result = mul_add_ps128(result, x, _mm_set1_ps(-0.0063627038107857969f));
    result = mul_add_ps128(result, x, _mm_set1_ps(5.8848627581431501e-05f));
    return clamp01_ps128(result);
}

static inline __m256 pow_2_4_approx_ps256(__m256 value)
{
    __m256 x = clamp01_ps(value);
    __m256 result = _mm256_set1_ps(0.19793557156307165f);
    result = mul_add_ps256(result, x, _mm256_set1_ps(-0.82618495954554561f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(1.4707482247061447f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(-1.531951986866908f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(1.3616148662343013f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(0.33415980439850684f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(-0.0063627038107857969f));
    result = mul_add_ps256(result, x, _mm256_set1_ps(5.8848627581431501e-05f));
    return clamp01_ps(result);
}

static inline __m128 pow_5_12_mantissa_poly_ps128(__m128 mantissa)
{
    __m128 result = _mm_set1_ps(-0.12658664160405411f);
    result = mul_add_ps128(result, mantissa, _mm_set1_ps(0.52286388692986663f));
    result = mul_add_ps128(result, mantissa, _mm_set1_ps(-0.94063400040164702f));
    result = mul_add_ps128(result, mantissa, _mm_set1_ps(1.2349191035162608f));
    result = mul_add_ps128(result, mantissa, _mm_set1_ps(0.30942415922968802f));
    return result;
}

static inline __m256 pow_5_12_mantissa_poly_ps256(__m256 mantissa)
{
    __m256 result = _mm256_set1_ps(-0.12658664160405411f);
    result = mul_add_ps256(result, mantissa, _mm256_set1_ps(0.52286388692986663f));
    result = mul_add_ps256(result, mantissa, _mm256_set1_ps(-0.94063400040164702f));
    result = mul_add_ps256(result, mantissa, _mm256_set1_ps(1.2349191035162608f));
    result = mul_add_ps256(result, mantissa, _mm256_set1_ps(0.30942415922968802f));
    return result;
}

/* Precomputed ldexpf(scale_table[e % 12], 5 * (e / 12)) for every biased
 * exponent field in [0, 127], which is every exponent a lane clamped to
 * [0, 1] can present. With e = field - 126 the split is floor(e / 12) and
 * e - 12 * floor(e / 12); the scale table spans [1, 24] and the power of two
 * spans [2^-55, 2^0], so each product stays normal and the exponent addition
 * is exact. See benchmarks/lch/experiments/make_pow512_table.py. */

static const float pow_5_12_scale_by_exponent[128] = {
    1.5700924586837752e-16f, 2.0958219885829208e-16f,
    2.797586717606378e-16f, 3.734330246157722e-16f,
    4.984732841203924e-16f, 6.653820058829224e-16f,
    8.881784197001252e-16f, 1.1855759522294867e-15f,
    1.5825540311815077e-15f, 2.1124561921985237e-15f,
    2.8197907155348637e-15f, 3.763969027514574e-15f,
    5.0242958677880805e-15f, 6.706630363465347e-15f,
    8.952277496340409e-15f, 1.1949856787704711e-14f,
    1.5951145091852556e-14f, 2.1292224188253518e-14f,
    2.842170943040401e-14f, 3.7938430471343576e-14f,
    5.0641728997808245e-14f, 6.759859815035276e-14f,
    9.023330289711564e-14f, 1.2044700888046638e-13f,
    1.6077746776921858e-13f, 2.146121716308911e-13f,
    2.864728798828931e-13f, 3.8239541720655075e-13f,
    5.104366429392818e-13f, 6.813511740241126e-13f,
    9.094947017729282e-13f, 1.2140297750829944e-12f,
    1.6205353279298638e-12f, 2.1631551408112883e-12f,
    2.8874656927077005e-12f, 3.854304284174924e-12f,
    5.1448789686149945e-12f, 6.867589492188515e-12f,
    9.167132156252579e-12f, 1.2236653350609624e-11f,
    1.6333972574057017e-11f, 2.1803237568771602e-11f,
    2.9103830456733704e-11f, 3.884895280265582e-11f,
    5.185713049375564e-11f, 6.922096450596122e-11f,
    9.239890216664642e-11f, 1.2333773709359757e-10f,
    1.6463612699567982e-10f, 2.1976286375003248e-10f,
    2.933482290000825e-10f, 3.9157290721950797e-10f,
    5.226871223698246e-10f, 6.977036022006913e-10f,
    9.313225746154785e-10f, 1.2431664896849863e-09f,
    1.6594281758001806e-09f, 2.215070864190759e-09f,
    2.9567648693326853e-09f, 3.946807586995122e-09f,
    5.268356063861754e-09f, 7.032411640001039e-09f,
    9.38714332800264e-09f, 1.2530333031024255e-08f,
    1.6725987915834386e-08f, 2.232651527042212e-08f,
    2.9802322387695312e-08f, 3.978132766991956e-08f,
    5.310170162560578e-08f, 7.08822676541043e-08f,
    9.461647581864593e-08f, 1.262978427838439e-07f,
    1.6858739404357614e-07f, 2.2503717248003326e-07f,
    3.003885864960845e-07f, 4.0097065699277616e-07f,
    5.352316133067003e-07f, 7.144484886535079e-07f,
    9.5367431640625e-07f, 1.273002485437426e-06f,
    1.699254452019385e-06f, 2.2682325649313374e-06f,
    3.0277272261966697e-06f, 4.041530969083005e-06f,
    5.3947966093944364e-06f, 7.201189519361064e-06f,
    9.612434767874704e-06f, 1.2831061023768837e-05f,
    1.712741162581441e-05f, 2.286235163691225e-05f,
    3.0517578125e-05f, 4.073607953399763e-05f,
    5.437614246462032e-05f, 7.25834420778028e-05f,
    9.688727123829343e-05f, 0.00012932899101065617f,
    0.00017263349150062197f, 0.00023043806461955406f,
    0.0003075979125719905f, 0.0004105939527606028f,
    0.0005480771720260612f, 0.000731595252381192f,
    0.0009765625f, 0.0013035545450879242f,
    0.0017400365588678501f, 0.0023226701464896895f,
    0.00310039267962539f, 0.004138527712340997f,
    0.005524271728019903f, 0.00737401806782573f,
    0.009843133202303697f, 0.013139006488339289f,
    0.017538469504833957f, 0.023411048076198145f,
    0.03125f, 0.041713745442813574f,
    0.055681169883771205f, 0.07432544468767006f,
    0.09921256574801247f, 0.1324328867949119f,
    0.1767766952966369f, 0.23596857817042335f,
    0.3149802624737183f, 0.42044820762685725f,
    0.5612310241546866f, 0.7491535384383406f,
    1.0f, 1.3348398541700344f,
};

static inline __m128 pow_1_over_2_4_approx_ps128(__m128 value)
{
    __m128 clamped = clamp01_ps128(value);
    __m128i bits = _mm_castps_si128(clamped);
    const __m128i mantissa_mask = _mm_set1_epi32(0x007FFFFF);
    const __m128i half_bias = _mm_set1_epi32(0x3F000000);
    __m128i exponent_field =
        _mm_and_si128(_mm_srli_epi32(bits, 23), _mm_set1_epi32(0xFF));
    __m128i mantissa_bits = _mm_or_si128(_mm_and_si128(bits, mantissa_mask),
                                         half_bias);
    __m128 mantissa = _mm_castsi128_ps(mantissa_bits);
    int scale_fields[4];
    _mm_storeu_si128((__m128i *)scale_fields, exponent_field);
    float scale_lanes[4];
    for (int lane = 0; lane < 4; ++lane) {
        scale_lanes[lane] = pow_5_12_scale_by_exponent[scale_fields[lane] & 127];
    }
    __m128 scale = _mm_loadu_ps(scale_lanes);
    /* The scalar loop guards the scale with `lane > 0.0f`. A non-negative
       clamped lane has a non-negative bit pattern, so comparing the bits with
       zero is the same test without leaving the vector domain. Subnormal lanes
       cannot influence this result: they sit far below the 0.0031308
       threshold, where linear_to_srgb selects the linear branch. */
    __m128 positive = _mm_castsi128_ps(_mm_cmpgt_epi32(bits, _mm_setzero_si128()));
    return clamp01_ps128(_mm_mul_ps(pow_5_12_mantissa_poly_ps128(mantissa),
                                    _mm_and_ps(scale, positive)));
}

static inline __m256 pow_1_over_2_4_approx_ps256(__m256 value)
{
    __m256 clamped = clamp01_ps(value);
    __m256i bits = _mm256_castps_si256(clamped);
    const __m256i mantissa_mask = _mm256_set1_epi32(0x007FFFFF);
    const __m256i half_bias = _mm256_set1_epi32(0x3F000000);
    __m256i exponent_field =
        _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xFF));
    __m256i mantissa_bits = _mm256_or_si256(_mm256_and_si256(bits, mantissa_mask),
                                            half_bias);
    __m256 mantissa = _mm256_castsi256_ps(mantissa_bits);
    __m256 scale = _mm256_i32gather_ps(pow_5_12_scale_by_exponent,
                                       exponent_field, 4);
    /* The scalar loop guards the scale with `lane > 0.0f`. A non-negative
       clamped lane has a non-negative bit pattern, so comparing the bits with
       zero is the same test without leaving the vector domain. Subnormal lanes
       cannot influence this result: they sit far below the 0.0031308
       threshold, where linear_to_srgb selects the linear branch. */
    __m256 positive = _mm256_castsi256_ps(_mm256_cmpgt_epi32(bits,
                                                              _mm256_setzero_si256()));
    return clamp01_ps(_mm256_mul_ps(pow_5_12_mantissa_poly_ps256(mantissa),
                                    _mm256_and_ps(scale, positive)));
}

static inline __m128 srgb_to_linear_ps128(__m128 value)
{
    __m128 threshold = _mm_set1_ps(0.04045f);
    __m128 linear = _mm_div_ps(value, _mm_set1_ps(12.92f));
    __m128 pow_input = _mm_div_ps(_mm_add_ps(value, _mm_set1_ps(0.055f)),
                                  _mm_set1_ps(1.055f));
    __m128 pow_mask = _mm_cmpgt_ps(value, threshold);
    return select_ps128(pow_mask, pow_2_4_approx_ps128(pow_input), linear);
}

static inline __m256 srgb_to_linear_ps256(__m256 value)
{
    __m256 threshold = _mm256_set1_ps(0.04045f);
    __m256 linear = _mm256_div_ps(value, _mm256_set1_ps(12.92f));
    __m256 pow_input = _mm256_div_ps(_mm256_add_ps(value, _mm256_set1_ps(0.055f)),
                                     _mm256_set1_ps(1.055f));
    __m256 pow_mask = _mm256_cmp_ps(value, threshold, _CMP_GT_OQ);
    return select_ps256(pow_mask, pow_2_4_approx_ps256(pow_input), linear);
}

static inline __m128 linear_to_srgb_ps128(__m128 value)
{
    __m128 clamped = clamp01_ps128(value);
    __m128 threshold = _mm_set1_ps(0.0031308f);
    __m128 linear = _mm_mul_ps(clamped, _mm_set1_ps(12.92f));
    __m128 pow_mask = _mm_cmpgt_ps(clamped, threshold);
    __m128 pow_part = _mm_sub_ps(
        _mm_mul_ps(_mm_set1_ps(1.055f), pow_1_over_2_4_approx_ps128(clamped)),
        _mm_set1_ps(0.055f)
    );
    return clamp01_ps128(select_ps128(pow_mask, pow_part, linear));
}

static inline __m256 linear_to_srgb_ps256(__m256 value)
{
    __m256 clamped = clamp01_ps(value);
    __m256 threshold = _mm256_set1_ps(0.0031308f);
    __m256 linear = _mm256_mul_ps(clamped, _mm256_set1_ps(12.92f));
    __m256 pow_mask = _mm256_cmp_ps(clamped, threshold, _CMP_GT_OQ);
    __m256 pow_part = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_set1_ps(1.055f), pow_1_over_2_4_approx_ps256(clamped)),
        _mm256_set1_ps(0.055f)
    );
    return clamp01_ps(select_ps256(pow_mask, pow_part, linear));
}

/* Match glibc cbrtf on the positive normal lanes in the nonlinear Lab branch.
 * The float rounding before cubing and the float cube both reach the output.
 * A one-ULP change can shift the hue of a near-neutral color. */
#if defined(__GLIBC__) && defined(__AVX2__)
static inline __m256d cbrt_root3_pd4(__m256d remainder)
{
    __m256d below_two = _mm256_cmp_pd(remainder, _mm256_set1_pd(1.5), _CMP_LT_OQ);
    __m256d not_two = _mm256_blendv_pd(_mm256_set1_pd(1.2599210498948732),
                                       _mm256_set1_pd(1.0),
                                       _mm256_cmp_pd(remainder,
                                                     _mm256_set1_pd(0.5),
                                                     _CMP_LT_OQ));
    return _mm256_blendv_pd(_mm256_set1_pd(1.5874010519681996), not_two, below_two);
}

static inline __m256d cbrt_halley_pd4(__m256d mantissa, __m256d root3)
{
    __m256d estimate = _mm256_add_pd(
        _mm256_mul_pd(_mm256_sub_pd(_mm256_set1_pd(0.6975704602079228),
                                    _mm256_mul_pd(_mm256_set1_pd(0.19150216167871906),
                                                  mantissa)),
                      mantissa),
        _mm256_set1_pd(0.49265962052896956));
    __m128 estimate_float = _mm256_cvtpd_ps(estimate);
    __m128 cubed = _mm_mul_ps(_mm_mul_ps(estimate_float, estimate_float),
                              estimate_float);
    __m256d estimate_double = _mm256_cvtps_pd(estimate_float);
    __m256d cubed_double = _mm256_cvtps_pd(cubed);
    __m256d numerator = _mm256_mul_pd(
        _mm256_add_pd(_mm256_add_pd(mantissa, mantissa), cubed_double),
        estimate_double);
    __m256d denominator = _mm256_add_pd(mantissa,
                                        _mm256_add_pd(cubed_double, cubed_double));
    return _mm256_mul_pd(_mm256_div_pd(numerator, denominator), root3);
}

static inline __m128i cbrt_exponent_split_epi32(__m128i exponent_field,
                                                __m128i *remainder)
{
    __m128i thirds = _mm_srli_epi32(_mm_mullo_epi32(exponent_field,
                                                    _mm_set1_epi32(43691)), 17);
    *remainder = _mm_sub_epi32(exponent_field,
                               _mm_add_epi32(_mm_add_epi32(thirds, thirds), thirds));
    /* 2^floor(e/3) is an exact exponent-field shift, and 127 + third is
       thirds + 85. Lanes at or below 216/24389 are discarded by the caller's
       blend, and the split is defined for every field, so no guard is needed. */
    return _mm_slli_epi32(_mm_add_epi32(thirds, _mm_set1_epi32(85)), 23);
}

static inline __m128 cbrt_exact_ps128(__m128 value)
{
    __m128i bits = _mm_castps_si128(value);
    __m128i exponent_field =
        _mm_and_si128(_mm_srli_epi32(bits, 23), _mm_set1_epi32(0xFF));
    /* frexpf's mantissa: the lane's own mantissa bits with the exponent field
       rewritten to 126, which puts it in [0.5, 1). */
    __m128 mantissa = _mm_castsi128_ps(_mm_or_si128(
        _mm_and_si128(bits, _mm_set1_epi32(0x007FFFFF)),
        _mm_set1_epi32(0x3F000000)));
    __m128i remainder;
    __m128 scale = _mm_castsi128_ps(cbrt_exponent_split_epi32(exponent_field,
                                                              &remainder));
    __m256d root3 = cbrt_root3_pd4(_mm256_cvtepi32_pd(remainder));
    __m128 scaled = _mm256_cvtpd_ps(cbrt_halley_pd4(_mm256_cvtps_pd(mantissa),
                                                    root3));
    return _mm_mul_ps(scaled, scale);
}

static inline __m256 cbrt_exact_ps256(__m256 value)
{
    __m256i bits = _mm256_castps_si256(value);
    __m256i exponent_field =
        _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xFF));
    __m256 mantissa = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007FFFFF)),
        _mm256_set1_epi32(0x3F000000)));
    __m256i thirds = _mm256_srli_epi32(
        _mm256_mullo_epi32(exponent_field, _mm256_set1_epi32(43691)), 17);
    __m256i remainder = _mm256_sub_epi32(
        exponent_field, _mm256_add_epi32(_mm256_add_epi32(thirds, thirds), thirds));
    __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(thirds, _mm256_set1_epi32(85)), 23));
    __m256d root3_low = cbrt_root3_pd4(
        _mm256_cvtepi32_pd(_mm256_castsi256_si128(remainder)));
    __m256d root3_high = cbrt_root3_pd4(
        _mm256_cvtepi32_pd(_mm256_extracti128_si256(remainder, 1)));
    __m128 scaled_low = _mm256_cvtpd_ps(cbrt_halley_pd4(
        _mm256_cvtps_pd(_mm256_castps256_ps128(mantissa)), root3_low));
    __m128 scaled_high = _mm256_cvtpd_ps(cbrt_halley_pd4(
        _mm256_cvtps_pd(_mm256_extractf128_ps(mantissa, 1)), root3_high));
    __m256 scaled = _mm256_insertf128_ps(_mm256_castps128_ps256(scaled_low),
                                          scaled_high, 1);
    return _mm256_mul_ps(scaled, scale);
}
#endif

static inline __m128 xyz_to_lab_component_ps128(__m128 value)
{
    __m128 epsilon = _mm_set1_ps(216.0f / 24389.0f);
    __m128 kappa = _mm_set1_ps(24389.0f / 27.0f);
    __m128 linear = _mm_div_ps(_mm_add_ps(_mm_mul_ps(kappa, value),
                                          _mm_set1_ps(16.0f)),
                               _mm_set1_ps(116.0f));
    __m128 cbrt_mask = _mm_cmpgt_ps(value, epsilon);
#if defined(__GLIBC__) && defined(__AVX2__)
    return select_ps128(cbrt_mask, cbrt_exact_ps128(value), linear);
#else
    float lanes[4], converted[4];
    _mm_storeu_ps(lanes, value);
    for (int i = 0; i < 4; ++i) {
        converted[i] = lanes[i] > (216.0f / 24389.0f) ? cbrtf(lanes[i]) : 0.0f;
    }
    return select_ps128(cbrt_mask, _mm_loadu_ps(converted), linear);
#endif
}

static inline __m256 xyz_to_lab_component_ps256(__m256 value)
{
    __m256 epsilon = _mm256_set1_ps(216.0f / 24389.0f);
    __m256 kappa = _mm256_set1_ps(24389.0f / 27.0f);
    __m256 linear = _mm256_div_ps(_mm256_add_ps(_mm256_mul_ps(kappa, value),
                                                _mm256_set1_ps(16.0f)),
                                  _mm256_set1_ps(116.0f));
    __m256 cbrt_mask = _mm256_cmp_ps(value, epsilon, _CMP_GT_OQ);
#if defined(__GLIBC__) && defined(__AVX2__)
    return select_ps256(cbrt_mask, cbrt_exact_ps256(value), linear);
#else
    float lanes[8], converted[8];
    _mm256_storeu_ps(lanes, value);
    for (int i = 0; i < 8; ++i) {
        converted[i] = lanes[i] > (216.0f / 24389.0f) ? cbrtf(lanes[i]) : 0.0f;
    }
    return select_ps256(cbrt_mask, _mm256_loadu_ps(converted), linear);
#endif
}

static inline __m128 lab_to_xyz_component_ps128(__m128 value)
{
    __m128 epsilon = _mm_set1_ps(216.0f / 24389.0f);
    __m128 kappa = _mm_set1_ps(24389.0f / 27.0f);
    __m128 value_cubed = _mm_mul_ps(_mm_mul_ps(value, value), value);
    __m128 linear = _mm_div_ps(_mm_sub_ps(_mm_mul_ps(_mm_set1_ps(116.0f), value),
                                          _mm_set1_ps(16.0f)), kappa);
    return select_ps128(_mm_cmpgt_ps(value_cubed, epsilon), value_cubed, linear);
}

static inline __m256 lab_to_xyz_component_ps256(__m256 value)
{
    __m256 epsilon = _mm256_set1_ps(216.0f / 24389.0f);
    __m256 kappa = _mm256_set1_ps(24389.0f / 27.0f);
    __m256 value_cubed = _mm256_mul_ps(_mm256_mul_ps(value, value), value);
    __m256 linear = _mm256_div_ps(
        _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(116.0f), value),
                      _mm256_set1_ps(16.0f)),
        kappa
    );
    return select_ps256(_mm256_cmp_ps(value_cubed, epsilon, _CMP_GT_OQ), value_cubed, linear);
}

static inline void rgb_to_lab_ps128(__m128 r, __m128 g, __m128 b,
                                    __m128 *l, __m128 *a, __m128 *lab_b)
{
    __m128 red = srgb_to_linear_ps128(r);
    __m128 green = srgb_to_linear_ps128(g);
    __m128 blue = srgb_to_linear_ps128(b);

    __m128 x = mul_add_ps128(red, _mm_set1_ps(0.4124564f),
               mul_add_ps128(green, _mm_set1_ps(0.3575761f),
                             _mm_mul_ps(blue, _mm_set1_ps(0.1804375f))));
    __m128 y = mul_add_ps128(red, _mm_set1_ps(0.2126729f),
               mul_add_ps128(green, _mm_set1_ps(0.7151522f),
                             _mm_mul_ps(blue, _mm_set1_ps(0.0721750f))));
    __m128 z = mul_add_ps128(red, _mm_set1_ps(0.0193339f),
               mul_add_ps128(green, _mm_set1_ps(0.1191920f),
                             _mm_mul_ps(blue, _mm_set1_ps(0.9503041f))));

    __m128 fx = xyz_to_lab_component_ps128(_mm_div_ps(x, _mm_set1_ps(0.95047f)));
    __m128 fy = xyz_to_lab_component_ps128(y);
    __m128 fz = xyz_to_lab_component_ps128(_mm_div_ps(z, _mm_set1_ps(1.08883f)));

    *l = _mm_sub_ps(_mm_mul_ps(_mm_set1_ps(116.0f), fy), _mm_set1_ps(16.0f));
    *a = _mm_mul_ps(_mm_set1_ps(500.0f), _mm_sub_ps(fx, fy));
    *lab_b = _mm_mul_ps(_mm_set1_ps(200.0f), _mm_sub_ps(fy, fz));
}

static inline void rgb_to_lab_ps256(__m256 r, __m256 g, __m256 b,
                                    __m256 *l, __m256 *a, __m256 *lab_b)
{
    __m256 red = srgb_to_linear_ps256(r);
    __m256 green = srgb_to_linear_ps256(g);
    __m256 blue = srgb_to_linear_ps256(b);

    __m256 x = mul_add_ps256(red, _mm256_set1_ps(0.4124564f),
               mul_add_ps256(green, _mm256_set1_ps(0.3575761f),
                             _mm256_mul_ps(blue, _mm256_set1_ps(0.1804375f))));
    __m256 y = mul_add_ps256(red, _mm256_set1_ps(0.2126729f),
               mul_add_ps256(green, _mm256_set1_ps(0.7151522f),
                             _mm256_mul_ps(blue, _mm256_set1_ps(0.0721750f))));
    __m256 z = mul_add_ps256(red, _mm256_set1_ps(0.0193339f),
               mul_add_ps256(green, _mm256_set1_ps(0.1191920f),
                             _mm256_mul_ps(blue, _mm256_set1_ps(0.9503041f))));

    __m256 fx = xyz_to_lab_component_ps256(_mm256_div_ps(x, _mm256_set1_ps(0.95047f)));
    __m256 fy = xyz_to_lab_component_ps256(y);
    __m256 fz = xyz_to_lab_component_ps256(_mm256_div_ps(z, _mm256_set1_ps(1.08883f)));

    *l = _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(116.0f), fy), _mm256_set1_ps(16.0f));
    *a = _mm256_mul_ps(_mm256_set1_ps(500.0f), _mm256_sub_ps(fx, fy));
    *lab_b = _mm256_mul_ps(_mm256_set1_ps(200.0f), _mm256_sub_ps(fy, fz));
}

static inline void lab_to_rgb_ps128(__m128 l, __m128 a, __m128 lab_b,
                                    __m128 *r, __m128 *g, __m128 *b)
{
    __m128 fy = _mm_div_ps(_mm_add_ps(l, _mm_set1_ps(16.0f)), _mm_set1_ps(116.0f));
    __m128 fx = _mm_add_ps(fy, _mm_div_ps(a, _mm_set1_ps(500.0f)));
    __m128 fz = _mm_sub_ps(fy, _mm_div_ps(lab_b, _mm_set1_ps(200.0f)));

    __m128 x = _mm_mul_ps(_mm_set1_ps(0.95047f), lab_to_xyz_component_ps128(fx));
    __m128 y = lab_to_xyz_component_ps128(fy);
    __m128 z = _mm_mul_ps(_mm_set1_ps(1.08883f), lab_to_xyz_component_ps128(fz));

    __m128 red = mul_add_ps128(x, _mm_set1_ps(3.2404542f),
                 mul_add_ps128(y, _mm_set1_ps(-1.5371385f),
                               _mm_mul_ps(z, _mm_set1_ps(-0.4985314f))));
    __m128 green = mul_add_ps128(x, _mm_set1_ps(-0.9692660f),
                   mul_add_ps128(y, _mm_set1_ps(1.8760108f),
                                 _mm_mul_ps(z, _mm_set1_ps(0.0415560f))));
    __m128 blue = mul_add_ps128(x, _mm_set1_ps(0.0556434f),
                  mul_add_ps128(y, _mm_set1_ps(-0.2040259f),
                                _mm_mul_ps(z, _mm_set1_ps(1.0572252f))));

    *r = linear_to_srgb_ps128(red);
    *g = linear_to_srgb_ps128(green);
    *b = linear_to_srgb_ps128(blue);
}

static inline void lab_to_rgb_ps256(__m256 l, __m256 a, __m256 lab_b,
                                    __m256 *r, __m256 *g, __m256 *b)
{
    __m256 fy = _mm256_div_ps(_mm256_add_ps(l, _mm256_set1_ps(16.0f)),
                              _mm256_set1_ps(116.0f));
    __m256 fx = _mm256_add_ps(fy, _mm256_div_ps(a, _mm256_set1_ps(500.0f)));
    __m256 fz = _mm256_sub_ps(fy, _mm256_div_ps(lab_b, _mm256_set1_ps(200.0f)));

    __m256 x = _mm256_mul_ps(_mm256_set1_ps(0.95047f), lab_to_xyz_component_ps256(fx));
    __m256 y = lab_to_xyz_component_ps256(fy);
    __m256 z = _mm256_mul_ps(_mm256_set1_ps(1.08883f), lab_to_xyz_component_ps256(fz));

    __m256 red = mul_add_ps256(x, _mm256_set1_ps(3.2404542f),
                  mul_add_ps256(y, _mm256_set1_ps(-1.5371385f),
                                _mm256_mul_ps(z, _mm256_set1_ps(-0.4985314f))));
    __m256 green = mul_add_ps256(x, _mm256_set1_ps(-0.9692660f),
                    mul_add_ps256(y, _mm256_set1_ps(1.8760108f),
                                  _mm256_mul_ps(z, _mm256_set1_ps(0.0415560f))));
    __m256 blue = mul_add_ps256(x, _mm256_set1_ps(0.0556434f),
                   mul_add_ps256(y, _mm256_set1_ps(-0.2040259f),
                                 _mm256_mul_ps(z, _mm256_set1_ps(1.0572252f))));

    *r = linear_to_srgb_ps256(red);
    *g = linear_to_srgb_ps256(green);
    *b = linear_to_srgb_ps256(blue);
}

static inline __m128 rgb_to_lab_l_ps128(__m128 r, __m128 g, __m128 b)
{
    __m128 red = srgb_to_linear_ps128(r);
    __m128 green = srgb_to_linear_ps128(g);
    __m128 blue = srgb_to_linear_ps128(b);

    __m128 y = mul_add_ps128(red, _mm_set1_ps(0.2126729f),
               mul_add_ps128(green, _mm_set1_ps(0.7151522f),
                             _mm_mul_ps(blue, _mm_set1_ps(0.0721750f))));

    __m128 fy = xyz_to_lab_component_ps128(y);
    return _mm_sub_ps(_mm_mul_ps(_mm_set1_ps(116.0f), fy), _mm_set1_ps(16.0f));
}

static inline void lch_blend_ps128(__m128 bg_r, __m128 bg_g, __m128 bg_b,
                                   __m128 fg_r, __m128 fg_g, __m128 fg_b,
                                   int use_l, int use_c, int use_h,
                                   __m128 *out_r, __m128 *out_g, __m128 *out_b)
{
    __m128 bg_l, bg_a, bg_lab_b;
    __m128 fg_l, fg_a, fg_lab_b;
    __m128 zero = _mm_set1_ps(0.0f);

    /* lch_color reads lightness from the background only and lch_lightness
       reads it from the foreground only, so on that side fx and fz are dead and
       cbrt(y) alone produces the channel the blend consumes. The channels the
       blend does not read are filled with zero and dropped by the optimiser.
       lch_hue and lch_chroma scale chroma or hue and need every channel of
       both sides, so they keep the full conversion. */
    if (use_c && use_h) {
        bg_l = rgb_to_lab_l_ps128(bg_r, bg_g, bg_b);
        bg_a = zero;
        bg_lab_b = zero;
    } else {
        rgb_to_lab_ps128(bg_r, bg_g, bg_b, &bg_l, &bg_a, &bg_lab_b);
    }
    if (use_l && !use_c && !use_h) {
        fg_l = rgb_to_lab_l_ps128(fg_r, fg_g, fg_b);
        fg_a = zero;
        fg_lab_b = zero;
    } else {
        rgb_to_lab_ps128(fg_r, fg_g, fg_b, &fg_l, &fg_a, &fg_lab_b);
    }

    __m128 out_l = use_l ? fg_l : bg_l;
    __m128 out_a = bg_a;
    __m128 out_lab_b = bg_lab_b;
    __m128 bg_chroma = _mm_sqrt_ps(mul_add_ps128(bg_a, bg_a, _mm_mul_ps(bg_lab_b, bg_lab_b)));
    __m128 fg_chroma = _mm_sqrt_ps(mul_add_ps128(fg_a, fg_a, _mm_mul_ps(fg_lab_b, fg_lab_b)));

    if (use_c && use_h) {
        out_a = fg_a;
        out_lab_b = fg_lab_b;
    } else if (use_c) {
        __m128 scale = _mm_div_ps(fg_chroma, bg_chroma);
        __m128 mask = _mm_cmpgt_ps(bg_chroma, zero);
        out_a = select_ps128(mask, _mm_mul_ps(bg_a, scale), fg_chroma);
        out_lab_b = select_ps128(mask, _mm_mul_ps(bg_lab_b, scale), zero);
    } else if (use_h) {
        __m128 scale = _mm_div_ps(bg_chroma, fg_chroma);
        __m128 mask = _mm_cmpgt_ps(fg_chroma, zero);
        out_a = select_ps128(mask, _mm_mul_ps(fg_a, scale), bg_a);
        out_lab_b = select_ps128(mask, _mm_mul_ps(fg_lab_b, scale), bg_lab_b);
    }

    lab_to_rgb_ps128(out_l, out_a, out_lab_b, out_r, out_g, out_b);
}

static inline __m256 rgb_to_lab_l_ps256(__m256 r, __m256 g, __m256 b)
{
    __m256 red = srgb_to_linear_ps256(r);
    __m256 green = srgb_to_linear_ps256(g);
    __m256 blue = srgb_to_linear_ps256(b);

    __m256 y = mul_add_ps256(red, _mm256_set1_ps(0.2126729f),
               mul_add_ps256(green, _mm256_set1_ps(0.7151522f),
                             _mm256_mul_ps(blue, _mm256_set1_ps(0.0721750f))));

    __m256 fy = xyz_to_lab_component_ps256(y);
    return _mm256_sub_ps(_mm256_mul_ps(_mm256_set1_ps(116.0f), fy),
                         _mm256_set1_ps(16.0f));
}

static inline void lch_blend_ps256(__m256 bg_r, __m256 bg_g, __m256 bg_b,
                                   __m256 fg_r, __m256 fg_g, __m256 fg_b,
                                   int use_l, int use_c, int use_h,
                                   __m256 *out_r, __m256 *out_g, __m256 *out_b)
{
    __m256 bg_l, bg_a, bg_lab_b;
    __m256 fg_l, fg_a, fg_lab_b;
    __m256 zero = _mm256_set1_ps(0.0f);

    /* lch_color reads lightness from the background only and lch_lightness
       reads it from the foreground only, so on that side fx and fz are dead and
       cbrt(y) alone produces the channel the blend consumes. The channels the
       blend does not read are filled with zero and dropped by the optimiser.
       lch_hue and lch_chroma scale chroma or hue and need every channel of
       both sides, so they keep the full conversion. */
    if (use_c && use_h) {
        bg_l = rgb_to_lab_l_ps256(bg_r, bg_g, bg_b);
        bg_a = zero;
        bg_lab_b = zero;
    } else {
        rgb_to_lab_ps256(bg_r, bg_g, bg_b, &bg_l, &bg_a, &bg_lab_b);
    }
    if (use_l && !use_c && !use_h) {
        fg_l = rgb_to_lab_l_ps256(fg_r, fg_g, fg_b);
        fg_a = zero;
        fg_lab_b = zero;
    } else {
        rgb_to_lab_ps256(fg_r, fg_g, fg_b, &fg_l, &fg_a, &fg_lab_b);
    }

    __m256 out_l = use_l ? fg_l : bg_l;
    __m256 out_a = bg_a;
    __m256 out_lab_b = bg_lab_b;
    __m256 bg_chroma = _mm256_sqrt_ps(
        mul_add_ps256(bg_a, bg_a, _mm256_mul_ps(bg_lab_b, bg_lab_b))
    );
    __m256 fg_chroma = _mm256_sqrt_ps(
        mul_add_ps256(fg_a, fg_a, _mm256_mul_ps(fg_lab_b, fg_lab_b))
    );

    if (use_c && use_h) {
        out_a = fg_a;
        out_lab_b = fg_lab_b;
    } else if (use_c) {
        __m256 scale = _mm256_div_ps(fg_chroma, bg_chroma);
        __m256 mask = _mm256_cmp_ps(bg_chroma, zero, _CMP_GT_OQ);
        out_a = select_ps256(mask, _mm256_mul_ps(bg_a, scale), fg_chroma);
        out_lab_b = select_ps256(mask, _mm256_mul_ps(bg_lab_b, scale), zero);
    } else if (use_h) {
        __m256 scale = _mm256_div_ps(bg_chroma, fg_chroma);
        __m256 mask = _mm256_cmp_ps(fg_chroma, zero, _CMP_GT_OQ);
        out_a = select_ps256(mask, _mm256_mul_ps(fg_a, scale), bg_a);
        out_lab_b = select_ps256(mask, _mm256_mul_ps(fg_lab_b, scale), bg_lab_b);
    }

    lab_to_rgb_ps256(out_l, out_a, out_lab_b, out_r, out_g, out_b);
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__SSE4_1__)
static inline void load_color4(const BlendArray *input, npy_intp index,
                               __m128 *r, __m128 *g, __m128 *b, __m128 *a) {
    const npy_intp offset = index * input->channels;
    const __m128 scale = _mm_set1_ps(255.0f);
    const __m128 one = _mm_set1_ps(1.0f);
    if (input->is_uint8) {
        if (input->channels == 4) {
            const __m128 inv255 = _mm_set1_ps(1.0f / 255.0f);
            __m128i ri, gi, bi, ai;
            load_rgba4_u8_to_u32_sse(input->u8 + offset, &ri, &gi, &bi, &ai);
            *r = u32_to_unit_f32_sse(ri, inv255);
            *g = u32_to_unit_f32_sse(gi, inv255);
            *b = u32_to_unit_f32_sse(bi, inv255);
            *a = _mm_div_ps(_mm_cvtepi32_ps(ai), scale);
        } else {
            const __m128 inv255 = _mm_set1_ps(1.0f / 255.0f);
            load_rgb4_u8_to_unit_f32_sse(input->u8 + offset, inv255, r, g, b);
            *a = one;
        }
        return;
    }

    // Preserve division-based normalization for the triplet modes.
    if (input->channels == 4) {
        load_rgba4_f32_to_unit_f32_sse(input->f32 + offset, one, r, g, b, a);
        *a = _mm_div_ps(*a, scale);
    } else {
        load_rgb4_f32_to_unit_f32_sse(input->f32 + offset, _mm_set1_ps(1.0f), r, g, b);
        *a = one;
    }
    *r = _mm_div_ps(*r, scale);
    *g = _mm_div_ps(*g, scale);
    *b = _mm_div_ps(*b, scale);
}
#endif

#if SIMD_BLEND_MODES_X86 && defined(__AVX2__)
static inline void load_color8(const BlendArray *input, npy_intp index,
                               __m256 *r, __m256 *g, __m256 *b, __m256 *a) {
    const npy_intp offset = index * input->channels;
    const __m256 scale = _mm256_set1_ps(255.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    if (input->is_uint8) {
        if (input->channels == 4) {
            const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
            __m256i ri, gi, bi, ai;
            load_rgba8_u8_to_u32_avx2(input->u8 + offset, &ri, &gi, &bi, &ai);
            *r = u32_to_unit_f32_avx2(ri, inv255);
            *g = u32_to_unit_f32_avx2(gi, inv255);
            *b = u32_to_unit_f32_avx2(bi, inv255);
            *a = _mm256_div_ps(_mm256_cvtepi32_ps(ai), scale);
        } else {
            load_rgb8_u8(input->u8, 3, index, r, g, b);
            *a = one;
        }
        return;
    }

    // Preserve division-based normalization for the triplet modes.
    if (input->channels == 4) {
        load_rgba8_f32_to_unit_f32_avx2(input->f32 + offset, one, r, g, b, a);
        *a = _mm256_div_ps(*a, scale);
    } else {
        load_rgb8_f32_to_unit_f32_avx2(input->f32 + offset, _mm_set1_ps(1.0f), r, g, b);
        *a = one;
    }
    *r = _mm256_div_ps(*r, scale);
    *g = _mm256_div_ps(*g, scale);
    *b = _mm256_div_ps(*b, scale);
}
#endif

SIMD_BLEND_MODES_SPECIALIZE PyObject *blend_rgb_mode_simd(PyObject *args,
                                            blend_rgb_comp_fn comp_scalar,
                                            blend_rgb_comp_fn128 comp_sse,
                                            blend_rgb_comp_fn256 comp_avx)
{
    BlendArray background = {0};
    BlendArray foreground = {0};
    float opacity = 0.0f;
    npy_intp height = 0;
    npy_intp width = 0;
    const char *kernel_name = NULL;
    PyObject *kernel_hold = NULL;

    if (!parse_blend_inputs(args, &background, &foreground, &opacity, &height, &width,
                            &kernel_name, &kernel_hold)) {
        return NULL;
    }

    BlendOutput output = {0};
    if (opacity <= 0.0f) {
        if (!copy_background(&background, &output, height, width)) {
            Py_XDECREF(kernel_hold);
            release_blend_inputs(&background, &foreground);
            return NULL;
        }
        Py_XDECREF(kernel_hold);
        release_blend_inputs(&background, &foreground);
        return (PyObject *)output.array;
    }

    if (!alloc_output(&background, height, width, &output)) {
        Py_XDECREF(kernel_hold);
        release_blend_inputs(&background, &foreground);
        return NULL;
    }

    kernel_kind kernel = pick_kernel(kernel_name);
    npy_intp pixels = height * width;
    npy_intp index = 0;

    NPY_BEGIN_ALLOW_THREADS
#if SIMD_BLEND_MODES_X86
    const __m128 one128 = _mm_set1_ps(1.0f);
    const __m128 opacity128 = _mm_set1_ps(opacity);
    const __m256 one256 = _mm256_set1_ps(1.0f);
    const __m256 opacity256 = _mm256_set1_ps(opacity);

#if defined(__AVX2__)
    if (kernel == KERNEL_AVX2 && comp_avx) {
        for (; index + 7 < pixels; index += 8) {
            __m256 bg_r, bg_g, bg_b, bg_a;
            __m256 fg_r, fg_g, fg_b, fg_a;
            __m256 comp_r, comp_g, comp_b;

            load_color8(&background, index, &bg_r, &bg_g, &bg_b, &bg_a);
            load_color8(&foreground, index, &fg_r, &fg_g, &fg_b, &fg_a);

            __m256 comp_alpha = _mm256_mul_ps(_mm256_min_ps(bg_a, fg_a), opacity256);
            __m256 new_alpha = mul_add_ps256(_mm256_sub_ps(one256, bg_a), comp_alpha, bg_a);
            __m256 ratio = _mm256_div_ps(comp_alpha, new_alpha);
            __m256 mask = _mm256_cmp_ps(new_alpha, _mm256_set1_ps(0.0f), _CMP_GT_OQ);
            ratio = _mm256_blendv_ps(_mm256_set1_ps(0.0f), ratio, mask);

            comp_avx(bg_r, bg_g, bg_b, fg_r, fg_g, fg_b, &comp_r, &comp_g, &comp_b);
            __m256 out_r = mul_add_ps256(comp_r, ratio,
                                         _mm256_mul_ps(bg_r, _mm256_sub_ps(one256, ratio)));
            __m256 out_g = mul_add_ps256(comp_g, ratio,
                                         _mm256_mul_ps(bg_g, _mm256_sub_ps(one256, ratio)));
            __m256 out_b = mul_add_ps256(comp_b, ratio,
                                         _mm256_mul_ps(bg_b, _mm256_sub_ps(one256, ratio)));
            if (output.channels == 4) {
                if (output.is_uint8) {
                    store_rgba8_u8(&output, index, out_r, out_g, out_b, bg_a);
                } else {
                    store_rgba8_f32_from_unit_avx2(
                        output.f32 + (index * output.channels),
                        out_r,
                        out_g,
                        out_b,
                        bg_a
                    );
                }
            } else {
                store_rgb8(&output, index, out_r, out_g, out_b);
            }
        }
    }
#endif

#if defined(__SSE4_1__)
    if ((kernel == KERNEL_SSE42 || kernel == KERNEL_AVX2) && comp_sse) {
        for (; index + 3 < pixels; index += 4) {
            __m128 bg_r, bg_g, bg_b, bg_a;
            __m128 fg_r, fg_g, fg_b, fg_a;
            __m128 comp_r, comp_g, comp_b;

            load_color4(&background, index, &bg_r, &bg_g, &bg_b, &bg_a);
            load_color4(&foreground, index, &fg_r, &fg_g, &fg_b, &fg_a);

            __m128 comp_alpha = _mm_mul_ps(_mm_min_ps(bg_a, fg_a), opacity128);
            __m128 new_alpha = mul_add_ps128(_mm_sub_ps(one128, bg_a), comp_alpha, bg_a);
            __m128 ratio = _mm_div_ps(comp_alpha, new_alpha);
            __m128 mask = _mm_cmpgt_ps(new_alpha, _mm_set1_ps(0.0f));
            ratio = _mm_blendv_ps(_mm_set1_ps(0.0f), ratio, mask);

            comp_sse(bg_r, bg_g, bg_b, fg_r, fg_g, fg_b, &comp_r, &comp_g, &comp_b);
            __m128 out_r = mul_add_ps128(comp_r, ratio,
                                         _mm_mul_ps(bg_r, _mm_sub_ps(one128, ratio)));
            __m128 out_g = mul_add_ps128(comp_g, ratio,
                                         _mm_mul_ps(bg_g, _mm_sub_ps(one128, ratio)));
            __m128 out_b = mul_add_ps128(comp_b, ratio,
                                         _mm_mul_ps(bg_b, _mm_sub_ps(one128, ratio)));
            if (output.channels == 4) {
                if (output.is_uint8) {
                    store_rgba4_u8(&output, index, out_r, out_g, out_b, bg_a);
                } else {
                    store_rgba4_f32_from_unit_sse(
                        output.f32 + (index * output.channels),
                        out_r,
                        out_g,
                        out_b,
                        bg_a
                    );
                }
            } else {
                store_rgb4(&output, index, out_r, out_g, out_b);
            }
        }
    }
#endif
#endif

    for (; index < pixels; ++index) {
        npy_intp bg_base = index * background.channels;
        npy_intp fg_base = index * foreground.channels;
        npy_intp out_base = index * output.channels;

        rgb_triplet bg = {
            read_channel(&background, bg_base + 0),
            read_channel(&background, bg_base + 1),
            read_channel(&background, bg_base + 2),
        };
        rgb_triplet fg = {
            read_channel(&foreground, fg_base + 0),
            read_channel(&foreground, fg_base + 1),
            read_channel(&foreground, fg_base + 2),
        };
        float bg_alpha = background.channels == 4
            ? read_channel(&background, bg_base + 3)
            : 1.0f;
        float fg_alpha = foreground.channels == 4
            ? read_channel(&foreground, fg_base + 3)
            : 1.0f;
        float comp_alpha = fminf(bg_alpha, fg_alpha) * opacity;
        float new_alpha = bg_alpha + (1.0f - bg_alpha) * comp_alpha;
        float ratio = new_alpha == 0.0f ? 0.0f : comp_alpha / new_alpha;
        rgb_triplet comp = comp_scalar(bg, fg);

        write_channel(&output, out_base + 0, comp.r * ratio + bg.r * (1.0f - ratio));
        write_channel(&output, out_base + 1, comp.g * ratio + bg.g * (1.0f - ratio));
        write_channel(&output, out_base + 2, comp.b * ratio + bg.b * (1.0f - ratio));
        if (output.channels == 4) {
            write_channel(&output, out_base + 3, bg_alpha);
        }
    }
    NPY_END_ALLOW_THREADS

    Py_XDECREF(kernel_hold);
    release_blend_inputs(&background, &foreground);
    return (PyObject *)output.array;
}

#endif
