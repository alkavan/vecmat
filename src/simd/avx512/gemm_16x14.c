// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <immintrin.h>
#include <vecmat.h>

#if defined(VECMAT_USE_F64)

/**
 * @brief AVX-512 16×14 packed micro-kernel (f64).
 *
 * `acc` is column-major with stride 16. `Ap` has 16 values per k and `Bp`
 * has 14. All 28 accumulators stay live, so each packed B value is read
 * once.
 *
 * @param acc Accumulator tile (16×14), updated in place.
 * @param Ap  Packed A panel, 16 values per k.
 * @param Bp  Packed B panel, 14 values per k.
 * @param K   Number of packed inner-dimension steps.
 */
void vm_gemm_ukernel_avx512_16x14(vm_float_t *acc, const vm_float_t *Ap,
                                  const vm_float_t *Bp, const int K)
{
    __m512d c00 = _mm512_loadu_pd(acc + 0);
    __m512d c10 = _mm512_loadu_pd(acc + 8);
    __m512d c01 = _mm512_loadu_pd(acc + 16);
    __m512d c11 = _mm512_loadu_pd(acc + 24);
    __m512d c02 = _mm512_loadu_pd(acc + 32);
    __m512d c12 = _mm512_loadu_pd(acc + 40);
    __m512d c03 = _mm512_loadu_pd(acc + 48);
    __m512d c13 = _mm512_loadu_pd(acc + 56);
    __m512d c04 = _mm512_loadu_pd(acc + 64);
    __m512d c14 = _mm512_loadu_pd(acc + 72);
    __m512d c05 = _mm512_loadu_pd(acc + 80);
    __m512d c15 = _mm512_loadu_pd(acc + 88);
    __m512d c06 = _mm512_loadu_pd(acc + 96);
    __m512d c16 = _mm512_loadu_pd(acc + 104);
    __m512d c07 = _mm512_loadu_pd(acc + 112);
    __m512d c17 = _mm512_loadu_pd(acc + 120);
    __m512d c08 = _mm512_loadu_pd(acc + 128);
    __m512d c18 = _mm512_loadu_pd(acc + 136);
    __m512d c09 = _mm512_loadu_pd(acc + 144);
    __m512d c19 = _mm512_loadu_pd(acc + 152);
    __m512d c0a = _mm512_loadu_pd(acc + 160);
    __m512d c1a = _mm512_loadu_pd(acc + 168);
    __m512d c0b = _mm512_loadu_pd(acc + 176);
    __m512d c1b = _mm512_loadu_pd(acc + 184);
    __m512d c0c = _mm512_loadu_pd(acc + 192);
    __m512d c1c = _mm512_loadu_pd(acc + 200);
    __m512d c0d = _mm512_loadu_pd(acc + 208);
    __m512d c1d = _mm512_loadu_pd(acc + 216);

    for (int k = 0; k < K; ++k) {
        const __m512d a0 = _mm512_loadu_pd(Ap + k * 16);
        const __m512d a1 = _mm512_loadu_pd(Ap + k * 16 + 8);
        const vm_float_t *b = Bp + k * 14;
        __m512d bv = _mm512_set1_pd(b[0]);
        c00 = _mm512_fmadd_pd(a0, bv, c00);
        c10 = _mm512_fmadd_pd(a1, bv, c10);
        bv = _mm512_set1_pd(b[1]);
        c01 = _mm512_fmadd_pd(a0, bv, c01);
        c11 = _mm512_fmadd_pd(a1, bv, c11);
        bv = _mm512_set1_pd(b[2]);
        c02 = _mm512_fmadd_pd(a0, bv, c02);
        c12 = _mm512_fmadd_pd(a1, bv, c12);
        bv = _mm512_set1_pd(b[3]);
        c03 = _mm512_fmadd_pd(a0, bv, c03);
        c13 = _mm512_fmadd_pd(a1, bv, c13);
        bv = _mm512_set1_pd(b[4]);
        c04 = _mm512_fmadd_pd(a0, bv, c04);
        c14 = _mm512_fmadd_pd(a1, bv, c14);
        bv = _mm512_set1_pd(b[5]);
        c05 = _mm512_fmadd_pd(a0, bv, c05);
        c15 = _mm512_fmadd_pd(a1, bv, c15);
        bv = _mm512_set1_pd(b[6]);
        c06 = _mm512_fmadd_pd(a0, bv, c06);
        c16 = _mm512_fmadd_pd(a1, bv, c16);
        bv = _mm512_set1_pd(b[7]);
        c07 = _mm512_fmadd_pd(a0, bv, c07);
        c17 = _mm512_fmadd_pd(a1, bv, c17);
        bv = _mm512_set1_pd(b[8]);
        c08 = _mm512_fmadd_pd(a0, bv, c08);
        c18 = _mm512_fmadd_pd(a1, bv, c18);
        bv = _mm512_set1_pd(b[9]);
        c09 = _mm512_fmadd_pd(a0, bv, c09);
        c19 = _mm512_fmadd_pd(a1, bv, c19);
        bv = _mm512_set1_pd(b[10]);
        c0a = _mm512_fmadd_pd(a0, bv, c0a);
        c1a = _mm512_fmadd_pd(a1, bv, c1a);
        bv = _mm512_set1_pd(b[11]);
        c0b = _mm512_fmadd_pd(a0, bv, c0b);
        c1b = _mm512_fmadd_pd(a1, bv, c1b);
        bv = _mm512_set1_pd(b[12]);
        c0c = _mm512_fmadd_pd(a0, bv, c0c);
        c1c = _mm512_fmadd_pd(a1, bv, c1c);
        bv = _mm512_set1_pd(b[13]);
        c0d = _mm512_fmadd_pd(a0, bv, c0d);
        c1d = _mm512_fmadd_pd(a1, bv, c1d);
    }

    _mm512_storeu_pd(acc + 0, c00);
    _mm512_storeu_pd(acc + 8, c10);
    _mm512_storeu_pd(acc + 16, c01);
    _mm512_storeu_pd(acc + 24, c11);
    _mm512_storeu_pd(acc + 32, c02);
    _mm512_storeu_pd(acc + 40, c12);
    _mm512_storeu_pd(acc + 48, c03);
    _mm512_storeu_pd(acc + 56, c13);
    _mm512_storeu_pd(acc + 64, c04);
    _mm512_storeu_pd(acc + 72, c14);
    _mm512_storeu_pd(acc + 80, c05);
    _mm512_storeu_pd(acc + 88, c15);
    _mm512_storeu_pd(acc + 96, c06);
    _mm512_storeu_pd(acc + 104, c16);
    _mm512_storeu_pd(acc + 112, c07);
    _mm512_storeu_pd(acc + 120, c17);
    _mm512_storeu_pd(acc + 128, c08);
    _mm512_storeu_pd(acc + 136, c18);
    _mm512_storeu_pd(acc + 144, c09);
    _mm512_storeu_pd(acc + 152, c19);
    _mm512_storeu_pd(acc + 160, c0a);
    _mm512_storeu_pd(acc + 168, c1a);
    _mm512_storeu_pd(acc + 176, c0b);
    _mm512_storeu_pd(acc + 184, c1b);
    _mm512_storeu_pd(acc + 192, c0c);
    _mm512_storeu_pd(acc + 200, c1c);
    _mm512_storeu_pd(acc + 208, c0d);
    _mm512_storeu_pd(acc + 216, c1d);
}

#else

/**
 * @brief AVX-512 16×14 packed micro-kernel (f32).
 *
 * `acc` is column-major with stride 16. One zmm holds a column. `Ap` has 16
 * values per k and `Bp` has 14.
 *
 * @param acc Accumulator tile (16×14), updated in place.
 * @param Ap  Packed A panel, 16 values per k.
 * @param Bp  Packed B panel, 14 values per k.
 * @param K   Number of packed inner-dimension steps.
 */
void vm_gemm_ukernel_avx512_16x14(vm_float_t *acc, const vm_float_t *Ap,
                                  const vm_float_t *Bp, const int K)
{
    __m512 c0 = _mm512_loadu_ps(acc + 0);
    __m512 c1 = _mm512_loadu_ps(acc + 16);
    __m512 c2 = _mm512_loadu_ps(acc + 32);
    __m512 c3 = _mm512_loadu_ps(acc + 48);
    __m512 c4 = _mm512_loadu_ps(acc + 64);
    __m512 c5 = _mm512_loadu_ps(acc + 80);
    __m512 c6 = _mm512_loadu_ps(acc + 96);
    __m512 c7 = _mm512_loadu_ps(acc + 112);
    __m512 c8 = _mm512_loadu_ps(acc + 128);
    __m512 c9 = _mm512_loadu_ps(acc + 144);
    __m512 c10 = _mm512_loadu_ps(acc + 160);
    __m512 c11 = _mm512_loadu_ps(acc + 176);
    __m512 c12 = _mm512_loadu_ps(acc + 192);
    __m512 c13 = _mm512_loadu_ps(acc + 208);
    for (int k = 0; k < K; ++k) {
        const __m512 a = _mm512_loadu_ps(Ap + k * 16);
        const vm_float_t *b = Bp + k * 14;
        c0 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[0]), c0);
        c1 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[1]), c1);
        c2 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[2]), c2);
        c3 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[3]), c3);
        c4 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[4]), c4);
        c5 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[5]), c5);
        c6 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[6]), c6);
        c7 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[7]), c7);
        c8 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[8]), c8);
        c9 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[9]), c9);
        c10 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[10]), c10);
        c11 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[11]), c11);
        c12 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[12]), c12);
        c13 = _mm512_fmadd_ps(a, _mm512_set1_ps(b[13]), c13);
    }
    _mm512_storeu_ps(acc + 0, c0);
    _mm512_storeu_ps(acc + 16, c1);
    _mm512_storeu_ps(acc + 32, c2);
    _mm512_storeu_ps(acc + 48, c3);
    _mm512_storeu_ps(acc + 64, c4);
    _mm512_storeu_ps(acc + 80, c5);
    _mm512_storeu_ps(acc + 96, c6);
    _mm512_storeu_ps(acc + 112, c7);
    _mm512_storeu_ps(acc + 128, c8);
    _mm512_storeu_ps(acc + 144, c9);
    _mm512_storeu_ps(acc + 160, c10);
    _mm512_storeu_ps(acc + 176, c11);
    _mm512_storeu_ps(acc + 192, c12);
    _mm512_storeu_ps(acc + 208, c13);
}

#endif
