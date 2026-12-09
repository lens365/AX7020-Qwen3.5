/* ==========================================================================
 *  bfp8_gemv_batch.c  --  batched BFP8 (W8A16) GEMV for Cortex-A9 / NEON
 *
 *  Same weight format and the same float arithmetic as bfp8_gemv() in
 *  qwen_kernels_opt.c, but ONE pass over the weight bytes serves B activation
 *  positions:
 *
 *      y[b*M + m] = sum_k  dot32( w[m, 64k .. 64k+63],
 *                                 xq[b, 64k .. 64k+63] )
 *                         * 2^(exps[m,k] - 134) * xscale[b,k]
 *
 *  where dot32 is an int32 accumulation and the outer sum is float32.
 *
 * ---------------------------------------------------------------------------
 *  Bit-exactness contract (read this before changing the epilogue)
 * ---------------------------------------------------------------------------
 *  For even M and K a multiple of 64 the output is bit-identical to calling
 *  the reference bfp8_gemv() B times, because all three rounding-relevant
 *  details are copied from it:
 *
 *   1. the per-block integer dot is accumulated in int32 in the same order:
 *      a0 <- elements 0..15 and 32..47, a1 <- elements 16..31 and 48..63,
 *      then a0+a1.  Same 4 x vmlal_s16 per 16 bytes as the reference.
 *   2. the float epilogue keeps a float32x4 accumulator ACROSS BLOCKS and
 *      collapses its four lanes only once, at the very end.  This is NOT the
 *      same rounding as a per-block scalar sum, so the obvious
 *      "sum += (float)s * escale * xscale" form would NOT be bit-identical.
 *   3. the per-block multiply order is (dot_f32 * 2^(e-134)) * xscale,
 *      matching vmulq_n_f32() then vmlaq_n_f32() in the reference.
 *
 *  The reference uses a DIFFERENT (scalar) epilogue for the last row when M is
 *  odd (qwen_kernels_opt.c lines 279-306), so bit-exactness is claimed for
 *  even M only.  All 150 real tensors have even M.
 *
 * ---------------------------------------------------------------------------
 *  K not a multiple of 64
 * ---------------------------------------------------------------------------
 *  The weight format itself defines num_blocks = K/64 and stores one exponent
 *  per block, so a K%64 tail is not representable.  The reference silently
 *  ignores it (its block loop runs b < K/64); this kernel does exactly the
 *  same: it processes nb*64 elements per row while still stepping rows by the
 *  caller's true K, so it never reads past the arrays the caller declared.
 *  For K < 64 it writes zeros, which is what the reference produces (its
 *  accumulator stays at zero), and it never crashes.
 *
 * ---------------------------------------------------------------------------
 *  Threading
 * ---------------------------------------------------------------------------
 *  There is deliberately NO OpenMP inside this file.  The caller
 *  parallelises over rows, which is what the engine already does for
 *  bfp8_gemv.  Because y is laid out [batch][row], a caller that splits M
 *  across threads cannot express its slice as a plain pointer offset, so
 *  bfp8_gemv_batch_rows() takes an explicit row range and an explicit y
 *  stride.  bfp8_gemv_batch() is the thin whole-matrix wrapper.
 *
 *      #pragma omp parallel for schedule(static)
 *      for (c = 0; c < nt; c++) {
 *          int m0 = M*c/nt, m1 = M*(c+1)/nt;
 *          bfp8_gemv_batch_rows(mant + m0*K, exps + m0*nb,
 *                               xq, xscale, 0, m1-m0, K, B, M, y + m0);
 *      }
 *
 *  Build:
 *      gcc -O3 -std=gnu99 -mcpu=cortex-a9 -mfpu=neon -mfloat-abi=hard \
 *          -c bfp8_gemv_batch.c
 *  Fallback path (portable, for validating the math):
 *      ... -DBGB_FORCE_SCALAR
 *
 *  Call bfp8_gemv_batch_init() ONCE from a single thread before the first use
 *  (same role as init_kernels() in qwen_kernels_opt.c: it fills the 2^(e-134)
 *  table).  The kernel also does it lazily, but the lazy path is only safe
 *  when the first call is not inside a parallel region.
 * ========================================================================== */

#define _POSIX_C_SOURCE 200809L

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define BGB_NEON 1
#endif

/* Force the portable path even when NEON is available (smoke testing). */
#if defined(BGB_FORCE_SCALAR)
#undef BGB_NEON
#endif

/* Prefetch distance in bytes for the weight stream.  96 is what the reference
 * kernel was tuned to (HARDWARE_LIMITS.md section 7 item 5: 96 beat 48 and
 * 128); it is exposed as a macro so it can be re-swept without editing code. */
#ifndef BGB_PFDIST
#define BGB_PFDIST 96
#endif

/* --------------------------------------------------------------------------
 *  Exponent table.  Values are exactly 2^(e-134); identical to the reference's
 *  EXP_SCALE[] because both come from ldexpf(1.0f, e-134) on the same libm.
 * -------------------------------------------------------------------------- */
static float BGB_EXP_SCALE[256];
static int   BGB_TAB_READY = 0;

void bfp8_gemv_batch_init(void)
{
    int i;
    if (BGB_TAB_READY) return;
    for (i = 0; i < 256; i++) BGB_EXP_SCALE[i] = ldexpf(1.0f, i - 134);
    BGB_TAB_READY = 1;
}

/* ==========================================================================
 *  NEON path
 * ========================================================================== */
#if defined(BGB_NEON)

#define BGB_PREF(p) __builtin_prefetch((const void *)(p), 0, 0)

/* One 16-byte weight chunk for batch j: 4 x vmlal_s16.
 * Reads bgb_wl_ / bgb_wh_ (the two widened halves of the shared weight
 * vector) and accumulates into a<j>0 / a<j>1, exactly like the reference. */
#define BGB_STEP(j)                                                          \
    do {                                                                     \
        const int16_t *bgb_xp_ =                                             \
            xq + ((size_t)(j) * (size_t)Kstride)                               \
               + ((size_t)k * 64) + (size_t)i;                               \
        int16x8_t bgb_xa_ = vld1q_s16(bgb_xp_);                              \
        int16x8_t bgb_xc_ = vld1q_s16(bgb_xp_ + 8);                          \
        a##j##0 = vmlal_s16(a##j##0, vget_low_s16(bgb_wl_),                  \
                            vget_low_s16(bgb_xa_));                          \
        a##j##0 = vmlal_s16(a##j##0, vget_high_s16(bgb_wl_),                 \
                            vget_high_s16(bgb_xa_));                         \
        a##j##1 = vmlal_s16(a##j##1, vget_low_s16(bgb_wh_),                  \
                            vget_low_s16(bgb_xc_));                          \
        a##j##1 = vmlal_s16(a##j##1, vget_high_s16(bgb_wh_),                 \
                            vget_high_s16(bgb_xc_));                         \
    } while (0);

/* The ';' above is part of the macro on purpose: BGB_STEPS_N concatenates
 * several BGB_STEP(j) expansions with no separator between them, so each one
 * has to terminate itself.  gcc 4.9.2 rejects the version without it. */

#define BGB_STEPS_1 BGB_STEP(0)
#define BGB_STEPS_2 BGB_STEPS_1 BGB_STEP(1)
#define BGB_STEPS_3 BGB_STEPS_2 BGB_STEP(2)
#define BGB_STEPS_4 BGB_STEPS_3 BGB_STEP(3)

/* Two int32x4 accumulators per (row, batch) per block; 8 for B=4, which is
 * what keeps the whole unrolled body inside the 16 Q registers together with
 * the 2 widened weight vectors and the 2 activation vectors. */
#define BGB_DECL_1 int32x4_t a00 = bgb_zero_, a01 = bgb_zero_;
#define BGB_DECL_2 BGB_DECL_1 int32x4_t a10 = bgb_zero_, a11 = bgb_zero_;
#define BGB_DECL_3 BGB_DECL_2 int32x4_t a20 = bgb_zero_, a21 = bgb_zero_;
#define BGB_DECL_4 BGB_DECL_3 int32x4_t a30 = bgb_zero_, a31 = bgb_zero_;

/* Per-block float epilogue, one per batch.  Order of operations is fixed:
 * cvt -> * 2^(e-134) -> * xscale -> accumulate.  Do not "simplify" this. */
#define BGB_EPI(j)                                                           \
    do {                                                                     \
        float32x4_t bgb_f_ =                                                 \
            vcvtq_f32_s32(vaddq_s32(a##j##0, a##j##1));                      \
        f##j = vmlaq_n_f32(f##j, vmulq_n_f32(bgb_f_, bgb_es_),               \
                           xscale[(size_t)(j) * (size_t)nb + (size_t)k]);    \
    } while (0);

#define BGB_EPIS_1 BGB_EPI(0)
#define BGB_EPIS_2 BGB_EPIS_1 BGB_EPI(1)
#define BGB_EPIS_3 BGB_EPIS_2 BGB_EPI(2)
#define BGB_EPIS_4 BGB_EPIS_3 BGB_EPI(3)

/* Final horizontal collapse, once per row per batch, in the reference's order
 * (vadd low+high, then vpadd, then lane 0). */
#define BGB_FIN(j)                                                           \
    do {                                                                     \
        float32x2_t bgb_r_ = vadd_f32(vget_low_f32(f##j),                    \
                                      vget_high_f32(f##j));                  \
        bgb_r_ = vpadd_f32(bgb_r_, bgb_r_);                                  \
        y[(size_t)(j) * (size_t)ystride + (size_t)m] =                       \
            vget_lane_f32(bgb_r_, 0);                                        \
    } while (0);

#define BGB_FINS_1 BGB_FIN(0)
#define BGB_FINS_2 BGB_FINS_1 BGB_FIN(1)
#define BGB_FINS_3 BGB_FINS_2 BGB_FIN(2)
#define BGB_FINS_4 BGB_FINS_3 BGB_FIN(3)

/* One whole output row for a compile-time batch count N (1..4).
 * Loop-carried names from the enclosing scope: mant, exps, Kstride, nb, xq,
 * xscale, ystride, y, m.
 *
 * Register pressure inside the inner i-loop is 8 (B=4 accumulators) + 2
 * (wl/wh) + 2 (xa/xc) = 12 of 16 Q registers.  f0..f3 are dead across that
 * loop and only live again in the per-block epilogue, so they do not add to
 * the peak.  That is the same budget the reference kernel runs at. */
#define BGB_BODY(N)                                                          \
    do {                                                                     \
        const int8_t  *bgb_row_ = mant + (size_t)m * (size_t)Kstride;          \
        const uint8_t *bgb_re_  = exps + (size_t)m * (size_t)nb;             \
        float32x4_t f0 = vdupq_n_f32(0.0f);                                  \
        float32x4_t f1 = vdupq_n_f32(0.0f);                                  \
        float32x4_t f2 = vdupq_n_f32(0.0f);                                  \
        float32x4_t f3 = vdupq_n_f32(0.0f);                                  \
        int k;                                                               \
        for (k = 0; k < nb; k++) {                                           \
            const int8_t *bgb_wb_ = bgb_row_ + (size_t)k * 64;               \
            const float   bgb_es_ = BGB_EXP_SCALE[bgb_re_[k]];               \
            int32x4_t bgb_zero_ = vdupq_n_s32(0);                            \
            BGB_DECL_##N                                                     \
            int i;                                                           \
            for (i = 0; i < 64; i += 16) {                                   \
                int8x16_t bgb_w_;                                            \
                int16x8_t bgb_wl_, bgb_wh_;                                  \
                BGB_PREF(bgb_wb_ + i + BGB_PFDIST);                          \
                bgb_w_  = vld1q_s8(bgb_wb_ + i);                             \
                bgb_wl_ = vmovl_s8(vget_low_s8(bgb_w_));                     \
                bgb_wh_ = vmovl_s8(vget_high_s8(bgb_w_));                    \
                BGB_STEPS_##N                                                \
            }                                                                \
            BGB_EPIS_##N                                                     \
        }                                                                    \
        BGB_FINS_##N                                                         \
        (void)f0; (void)f1; (void)f2; (void)f3;                              \
    } while (0)

static void bgb_run_rows(const int8_t *mant, const uint8_t *exps,
                         const int16_t *xq, const float *xscale,
                         int m_begin, int m_end, int Kstride, int nb, int B,
                         int ystride, float *y)
{
    int m;
    switch (B) {
    case 1:
        for (m = m_begin; m < m_end; m++) { BGB_BODY(1); }
        break;
    case 2:
        for (m = m_begin; m < m_end; m++) { BGB_BODY(2); }
        break;
    case 3:
        for (m = m_begin; m < m_end; m++) { BGB_BODY(3); }
        break;
    default:                      /* B == 4, guaranteed by the caller */
        for (m = m_begin; m < m_end; m++) { BGB_BODY(4); }
        break;
    }
}

/* ==========================================================================
 *  Portable fallback
 * ========================================================================== */
#else

static void bgb_run_rows(const int8_t *mant, const uint8_t *exps,
                         const int16_t *xq, const float *xscale,
                         int m_begin, int m_end, int Kstride, int nb, int B,
                         int ystride, float *y)
{
    int m, j, k, i;
    for (m = m_begin; m < m_end; m++) {
        const int8_t  *row = mant + (size_t)m * (size_t)Kstride;
        const uint8_t *re  = exps + (size_t)m * (size_t)nb;
        for (j = 0; j < B; j++) {
            const int16_t *xr = xq + (size_t)j * (size_t)Kstride;
            const float   *xs = xscale + (size_t)j * (size_t)nb;
            float sum = 0.0f;
            for (k = 0; k < nb; k++) {
                const int8_t  *wb = row + (size_t)k * 64;
                const int16_t *xb = xr + (size_t)k * 64;
                int32_t s = 0;
                for (i = 0; i < 64; i++) {
                    s += (int32_t)wb[i] * (int32_t)xb[i];
                }
                sum += (float)s * BGB_EXP_SCALE[re[k]] * xs[k];
            }
            y[(size_t)j * (size_t)ystride + (size_t)m] = sum;
        }
    }
}

#endif /* BGB_NEON */

/* ==========================================================================
 *  Public entry points
 * ========================================================================== */

/* Row range [m_begin, m_end), y laid out y[b*ystride + m].
 * Call this from inside an OpenMP parallel region, one contiguous row range
 * per thread.  No OpenMP here on purpose. */
void bfp8_gemv_batch_rows(const int8_t *mant, const uint8_t *exps,
                          const int16_t *xq, const float *xscale,
                          int m_begin, int m_end, int K, int B,
                          int ystride, float *y)
{
    int nb, b0;

    if (!BGB_TAB_READY) bfp8_gemv_batch_init();

    if (mant == NULL || exps == NULL || xq == NULL || xscale == NULL ||
        y == NULL) return;
    if (K <= 0 || B <= 0 || ystride <= 0) return;

    nb = K >> 6;                  /* K/64, exactly as the weight format does */

    if (m_begin < 0) m_begin = 0;
    if (m_end > ystride) m_end = ystride;   /* never write past the stride */
    if (m_end <= m_begin) return;

    if (nb <= 0) {
        /* K < 64: the format cannot represent even one block, so the reference
         * leaves its accumulator at zero and writes zeros.  Match that rather
         * than leaving y untouched. */
        int b2, m2;
        for (b2 = 0; b2 < B; b2++)
            for (m2 = m_begin; m2 < m_end; m2++)
                y[(size_t)b2 * (size_t)ystride + (size_t)m2] = 0.0f;
        return;
    }

    /* B > 4 (or any B we do not specialise) is handled by replaying groups of
     * at most 4.  The weight bytes are then read once per group of 4, which is
     * still B/4 times fewer passes than B separate GEMVs. */
    for (b0 = 0; b0 < B; b0 += 4) {
        int g = B - b0;
        if (g > 4) g = 4;
        /* Stride is the caller's K (activations are B*K, weights M*K), NOT
         * nb*64: the two differ when K is not a multiple of 64. */
        bgb_run_rows(mant, exps,
                     xq + (size_t)b0 * (size_t)K,
                     xscale + (size_t)b0 * (size_t)nb,
                     m_begin, m_end, K, nb, g,
                     ystride, y + (size_t)b0 * (size_t)ystride);
    }
}

/* Whole-matrix form.  y is B*M floats, y[b*M + m]. */
void bfp8_gemv_batch(const int8_t *mant, const uint8_t *exps,
                     const int16_t *xq, const float *xscale,
                     int M, int K, int B, float *y)
{
    if (M <= 0) return;
    bfp8_gemv_batch_rows(mant, exps, xq, xscale, 0, M, K, B, M, y);
}
