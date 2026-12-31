// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vecmat.h>

#if defined(VECMAT_ENABLE_AVX512F)
void vm_gemv_n_avx512(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                      int m, int n, const vm_float_t *x);
void vm_gemv_t_avx512(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                      int m, int n, const vm_float_t *x);
#endif
#if defined(VECMAT_ENABLE_AVX2)
void vm_gemv_n_avx2(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                    int m, int n, const vm_float_t *x);
void vm_gemv_t_avx2(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                    int m, int n, const vm_float_t *x);
#endif
#if defined(VECMAT_ENABLE_NEON)
void vm_gemv_n_neon(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                    int m, int n, const vm_float_t *x);
void vm_gemv_t_neon(vm_float_t *y, vm_float_t alpha, const vm_float_t *A,
                    int m, int n, const vm_float_t *x);
#endif

/**
 * @brief Column-major element pointer `data[r + c * rows]`.
 *
 * Callers already checked the matrix and the indices.
 *
 * @param m Matrix.
 * @param r Row index.
 * @param c Column index.
 *
 * @return Pointer to element (r, c).
 */
static vm_float_t *mat_at(const vm_mat *m, const int r, const int c)
{
    return &m->data[r + c * m->rows];
}

void vm_matvec(vm_float_t *y, const vm_mat *A, const vm_float_t *x)
{
    if (!y || !A || !A->data || !x || A->rows <= 0 || A->cols <= 0) {
        return;
    }

    const int m = A->rows;
    const int n = A->cols;
    for (int i = 0; i < m; ++i) {
        y[i] = VM_F(0.0);
    }
    for (int j = 0; j < n; ++j) {
        vm_axpy(y, x[j], mat_at(A, 0, j), m);
    }
}

void vm_gemv(vm_float_t *y, const vm_float_t alpha, const vm_mat *A, const vm_float_t *x,
             const vm_float_t beta, const bool trans)
{
    if (!y || !A || !A->data || A->rows <= 0 || A->cols <= 0) {
        return;
    }

    if (alpha != VM_F(0.0) && !x) {
        return;
    }

    const int m = A->rows;
    const int n = A->cols;
    const int x_len = trans ? m : n;
    const int y_len = trans ? n : m;

    const vm_float_t *x_use = x;
    vm_float_t *scratch = NULL;
    if (alpha != VM_F(0.0) && y == x) {
        scratch = (vm_float_t *)malloc((size_t)x_len * sizeof(vm_float_t));
        if (!scratch) {
            return;
        }
        memcpy(scratch, x, (size_t)x_len * sizeof(vm_float_t));
        x_use = scratch;
    }

    if (beta == VM_F(0.0)) {
        for (int i = 0; i < y_len; ++i) {
            y[i] = VM_F(0.0);
        }
    } else if (beta != VM_F(1.0)) {
        for (int i = 0; i < y_len; ++i) {
            y[i] *= beta;
        }
    }

    if (alpha != VM_F(0.0)) {
        if (!trans) {
            if (m >= 16) {
#if defined(VECMAT_ENABLE_AVX512F)
                if (vm_cpu_has(VM_LEVEL_AVX512)) {
                    vm_gemv_n_avx512(y, alpha, A->data, m, n, x_use);
                } else
#endif
#if defined(VECMAT_ENABLE_AVX2)
                if (vm_cpu_has(VM_LEVEL_AVX2)) {
                    vm_gemv_n_avx2(y, alpha, A->data, m, n, x_use);
                } else
#endif
#if defined(VECMAT_ENABLE_NEON)
                if (vm_cpu_has(VM_LEVEL_NEON)) {
                    vm_gemv_n_neon(y, alpha, A->data, m, n, x_use);
                } else
#endif
                {
                    for (int j = 0; j < n; ++j) {
                        vm_axpy(y, alpha * x_use[j], mat_at(A, 0, j), m);
                    }
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    vm_axpy(y, alpha * x_use[j], mat_at(A, 0, j), m);
                }
            }
        } else if (m >= 16) {
#if defined(VECMAT_ENABLE_AVX512F)
            if (vm_cpu_has(VM_LEVEL_AVX512)) {
                vm_gemv_t_avx512(y, alpha, A->data, m, n, x_use);
            } else
#endif
#if defined(VECMAT_ENABLE_AVX2)
            if (vm_cpu_has(VM_LEVEL_AVX2)) {
                vm_gemv_t_avx2(y, alpha, A->data, m, n, x_use);
            } else
#endif
#if defined(VECMAT_ENABLE_NEON)
            if (vm_cpu_has(VM_LEVEL_NEON)) {
                vm_gemv_t_neon(y, alpha, A->data, m, n, x_use);
            } else
#endif
            {
                for (int j = 0; j < n; ++j) {
                    y[j] += alpha * vm_dot(mat_at(A, 0, j), x_use, m);
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                y[j] += alpha * vm_dot(mat_at(A, 0, j), x_use, m);
            }
        }
    }

    free(scratch);
}

void vm_ger(vm_mat *A, const vm_float_t alpha, const vm_float_t *x, const vm_float_t *y)
{
    if (!A || !A->data || A->rows <= 0 || A->cols <= 0 || alpha == VM_F(0.0)) {
        return;
    }

    if (!x || !y) {
        return;
    }

    for (int j = 0; j < A->cols; ++j) {
        vm_axpy(mat_at(A, 0, j), alpha * y[j], x, A->rows);
    }
}

void vm_syr(vm_mat *A, const vm_float_t alpha, const vm_float_t *x)
{
    if (!A || !A->data || A->rows <= 0 || A->rows != A->cols || alpha == VM_F(0.0)) {
        return;
    }

    if (!x) {
        return;
    }

    const int n = A->rows;
    for (int j = 0; j < n; ++j) {
        vm_axpy(mat_at(A, j, j), alpha * x[j], x + j, n - j);
    }
}

bool vm_trsv(const vm_mat *A, vm_float_t *x, const bool lower, const bool trans, const bool unit)
{
    if (!A || !A->data || !x || A->rows <= 0 || A->rows != A->cols) {
        return false;
    }

    const int n = A->rows;
    vm_float_t scale = VM_F(0.0);
    if (!unit) {
        for (int i = 0; i < n; ++i) {
            const vm_float_t a = VECMAT_FABS(*mat_at(A, i, i));
            if (a > scale) {
                scale = a;
            }
        }
    }

    const vm_float_t tol = (scale > VM_F(0.0))
        ? VECMAT_EPSILON * (vm_float_t)n * scale
        : VECMAT_EPSILON;

    /* No-transpose: right-looking contiguous column axpy. */
    /* Transpose: left-looking contiguous column vm_dot. */
    if (!trans) {
        if (lower) {
            for (int j = 0; j < n; ++j) {
                if (!unit) {
                    const vm_float_t dj = *mat_at(A, j, j);
                    if (VECMAT_FABS(dj) <= tol) {
                        return false;
                    }
                    x[j] /= dj;
                }
                if (j + 1 < n) {
                    vm_axpy(x + j + 1, -x[j], mat_at(A, j + 1, j), n - j - 1);
                }
            }
        } else {
            for (int j = n - 1; j >= 0; --j) {
                if (!unit) {
                    const vm_float_t dj = *mat_at(A, j, j);
                    if (VECMAT_FABS(dj) <= tol) {
                        return false;
                    }
                    x[j] /= dj;
                }
                if (j > 0) {
                    vm_axpy(x, -x[j], mat_at(A, 0, j), j);
                }
            }
        }
    } else if (!lower) {
        /* Uᵀ x = b. Column j of U holds U[0:j, j] above the diagonal. */
        for (int j = 0; j < n; ++j) {
            vm_float_t s = x[j];
            if (j > 0) {
                s -= vm_dot(mat_at(A, 0, j), x, j);
            }
            if (!unit) {
                const vm_float_t dj = *mat_at(A, j, j);
                if (VECMAT_FABS(dj) <= tol) {
                    return false;
                }
                s /= dj;
            }
            x[j] = s;
        }
    } else {
        /* Lᵀ x = b. Column j of L holds L[j+1:n, j] below the diagonal. */
        for (int j = n - 1; j >= 0; --j) {
            vm_float_t s = x[j];
            if (j + 1 < n) {
                s -= vm_dot(mat_at(A, j + 1, j), x + j + 1, n - j - 1);
            }
            if (!unit) {
                const vm_float_t dj = *mat_at(A, j, j);
                if (VECMAT_FABS(dj) <= tol) {
                    return false;
                }
                s /= dj;
            }
            x[j] = s;
        }
    }

    return true;
}

void vm_symv(vm_float_t *y, const vm_mat *A, const vm_float_t *x)
{
    if (!y || !A || !A->data || !x || A->rows <= 0 || A->rows != A->cols) {
        return;
    }

    const int n = A->rows;
    for (int i = 0; i < n; ++i) {
        y[i] = VM_F(0.0);
    }

    /* Lower triangle only. */
    for (int j = 0; j < n; ++j) {
        vm_axpy(y + j, x[j], mat_at(A, j, j), n - j);
        if (j + 1 < n) {
            y[j] += vm_dot(mat_at(A, j + 1, j), x + j + 1, n - j - 1);
        }
    }
}

/**
 * @brief One Jacobi rotation for dense syev. Rotates columns p,q of A and of V.
 */
static void syev_jacobi_rotate(vm_mat *A, vm_mat *V, const int p, const int q, const vm_float_t tol)
{
    const int n = A->rows;
    const vm_float_t app = vm_mat_get(A, p, p);
    const vm_float_t aqq = vm_mat_get(A, q, q);
    const vm_float_t apq = vm_mat_get(A, p, q);
    const vm_float_t pair = VECMAT_FABS(app) + VECMAT_FABS(aqq);
    if (VECMAT_FABS(apq) <= tol * (VM_F(1.0) + pair)) {
        return;
    }

    const vm_float_t tau = (aqq - app) / (VM_F(2.0) * apq);
    const vm_float_t t = (tau >= VM_F(0.0))
        ? VM_F(1.0) / (tau + VECMAT_SQRT(VM_F(1.0) + tau * tau))
        : VM_F(-1.0) / (-tau + VECMAT_SQRT(VM_F(1.0) + tau * tau));
    const vm_float_t c = VM_F(1.0) / VECMAT_SQRT(VM_F(1.0) + t * t);
    const vm_float_t s = t * c;

    for (int i = 0; i < n; ++i) {
        if (i == p || i == q) {
            continue;
        }

        const vm_float_t aip = vm_mat_get(A, i, p);
        const vm_float_t aiq = vm_mat_get(A, i, q);
        const vm_float_t np = c * aip - s * aiq;
        const vm_float_t nq = s * aip + c * aiq;

        vm_mat_set(A, i, p, np);
        vm_mat_set(A, p, i, np);
        vm_mat_set(A, i, q, nq);
        vm_mat_set(A, q, i, nq);
    }

    vm_mat_set(A, p, p, c * c * app - VM_F(2.0) * s * c * apq + s * s * aqq);
    vm_mat_set(A, q, q, s * s * app + VM_F(2.0) * s * c * apq + c * c * aqq);
    vm_mat_set(A, p, q, VM_F(0.0));
    vm_mat_set(A, q, p, VM_F(0.0));

    if (V) {
        for (int i = 0; i < n; ++i) {
            const vm_float_t vip = vm_mat_get(V, i, p);
            const vm_float_t viq = vm_mat_get(V, i, q);
            vm_mat_set(V, i, p, c * vip - s * viq);
            vm_mat_set(V, i, q, s * vip + c * viq);
        }
    }
}

bool vm_syev(vm_mat *A, vm_float_t *eigenvalues, vm_mat *V)
{
    if (!A || !A->data || !eigenvalues || A->rows <= 0 || A->rows != A->cols) {
        return false;
    }

    const int n = A->rows;
    if (V && (V->rows != n || V->cols != n || !V->data)) {
        return false;
    }

    /* Symmetrize lower into upper so Jacobi sees a full symmetric matrix. */
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) {
            const vm_float_t a = vm_mat_get(A, i, j);
            vm_mat_set(A, j, i, a);
        }
    }

    if (V) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                vm_mat_set(V, i, j, (i == j) ? VM_F(1.0) : VM_F(0.0));
            }
        }
    }

    vm_float_t scale = VM_F(0.0);
    for (int i = 0; i < n * n; ++i) {
        const vm_float_t a = VECMAT_FABS(A->data[i]);
        if (a > scale) {
            scale = a;
        }
    }

    const vm_float_t tol = (scale > VM_F(0.0))
        ? VECMAT_EPSILON * (vm_float_t)n * scale
        : VECMAT_EPSILON;

    const int max_sweeps = 32;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        vm_float_t off = VM_F(0.0);
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                off += VECMAT_FABS(vm_mat_get(A, i, j));
            }
        }

        if (off <= tol) {
            break;
        }

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                syev_jacobi_rotate(A, V, p, q, tol);
            }
        }
    }

    /* Diagonal is the eigenvalues; sort descending with column swaps. */
    for (int i = 0; i < n; ++i) {
        eigenvalues[i] = vm_mat_get(A, i, i);
    }

    for (int i = 0; i < n - 1; ++i) {
        int max_j = i;
        for (int j = i + 1; j < n; ++j) {
            if (eigenvalues[j] > eigenvalues[max_j]) {
                max_j = j;
            }
        }

        if (max_j != i) {
            const vm_float_t tmp = eigenvalues[i];
            eigenvalues[i] = eigenvalues[max_j];
            eigenvalues[max_j] = tmp;
            /* Swap columns i and max_j in A (optional) and V. */
            for (int r = 0; r < n; ++r) {
                const vm_float_t ta = vm_mat_get(A, r, i);
                vm_mat_set(A, r, i, vm_mat_get(A, r, max_j));
                vm_mat_set(A, r, max_j, ta);

                if (V) {
                    const vm_float_t tv = vm_mat_get(V, r, i);
                    vm_mat_set(V, r, i, vm_mat_get(V, r, max_j));
                    vm_mat_set(V, r, max_j, tv);
                }
            }
        }
    }

    return true;
}

bool vm_laplacian(vm_mat *L, const vm_mat *A)
{
    if (!L || !A || !A->data || A->rows <= 0 || A->rows != A->cols) {
        return false;
    }

    const int n = A->rows;
    if (!L->data || L->rows != n || L->cols != n) {
        vm_mat_free(L);
        *L = vm_mat_alloc(n, n);
        if (!L->data) {
            return false;
        }
    }

    for (int i = 0; i < n; ++i) {
        vm_float_t d = VM_F(0.0);
        for (int j = 0; j < n; ++j) {
            const vm_float_t a = vm_mat_get(A, i, j);
            d += a;
            if (i != j) {
                vm_mat_set(L, i, j, -a);
            }
        }
        vm_mat_set(L, i, i, d);
    }

    return true;
}

bool vm_syev_topk(const vm_mat *A, const int k,
                  vm_float_t *eigenvalues, vm_mat *eigenvectors)
{
    if (!A || !A->data || !eigenvalues || !eigenvectors ||
        A->rows <= 0 || A->rows != A->cols || k <= 0 || k > A->rows) {
        return false;
    }

    const int n = A->rows;
    if (eigenvectors->rows != n || eigenvectors->cols != k || !eigenvectors->data) {
        return false;
    }

    vm_mat Ac = { 0 };
    if (!vm_mat_copy(&Ac, A)) {
        return false;
    }

    vm_mat V = vm_mat_alloc(n, n);
    if (!V.data) {
        vm_mat_free(&Ac);
        return false;
    }

    vm_float_t *ev = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    if (!ev) {
        vm_mat_free(&Ac);
        vm_mat_free(&V);
        return false;
    }

    const bool ok = vm_syev(&Ac, ev, &V);
    if (ok) {
        for (int i = 0; i < k; ++i) {
            eigenvalues[i] = ev[i];
            for (int r = 0; r < n; ++r) {
                vm_mat_set(eigenvectors, r, i, vm_mat_get(&V, r, i));
            }
        }
    }

    free(ev);
    vm_mat_free(&Ac);
    vm_mat_free(&V);
    return ok;
}

/*
 * Nearest-neighbor spacing on an ascending buffer. No sort, no allocation.
 * The mean is the average of consecutive gaps. Histogram and pair
 * correlation divide by that mean. The pair window is fixed at 0.25.
 */
static vm_float_t spacing_nan(void)
{
    return VECMAT_NAN();
}

/* 1 when every value is finite and each gap is >= 0. Writes the mean of the gaps. */
static int gaps_mean(const vm_float_t *ev, const int n, vm_float_t *mean)
{
    if (!ev || n < 2) {
        return 0;
    }

    vm_float_t sum = VM_F(0.0);
    for (int i = 0; i < n - 1; ++i) {
        const vm_float_t left = ev[i];
        const vm_float_t right = ev[i + 1];
        if (!isfinite(left) || !isfinite(right)) {
            return 0;
        }
        const vm_float_t gap = right - left;
        if (!(gap >= VM_F(0.0))) {
            return 0;
        }
        sum += gap;
    }

    const vm_float_t m = sum / (vm_float_t)(n - 1);
    if (!isfinite(m)) {
        return 0;
    }
    *mean = m;

    return 1;
}

vm_float_t vm_nn_spacing_mean(const vm_float_t *eigenvalues, const int n)
{
    vm_float_t mean = VM_F(0.0);
    if (!gaps_mean(eigenvalues, n, &mean) || !(mean > VM_F(0.0))) {
        return spacing_nan();
    }
    return mean;
}

bool vm_nn_spacing_hist(const vm_float_t *eigenvalues, const int n,
                        const vm_float_t s_min, const vm_float_t s_max,
                        vm_float_t *hist, const int bins)
{
    if (!hist || bins <= 0 || !isfinite(s_min) || !isfinite(s_max) || !(s_min < s_max)) {
        return false;
    }

    vm_float_t mean = VM_F(0.0);
    if (!gaps_mean(eigenvalues, n, &mean) || !(mean > VM_F(0.0))) {
        return false;
    }

    const vm_float_t width = (s_max - s_min) / (vm_float_t)bins;
    if (!(width > VM_F(0.0)) || !isfinite(width)) {
        return false;
    }

    for (int b = 0; b < bins; ++b) {
        hist[b] = VM_F(0.0);
    }

    const vm_float_t bin_count = (vm_float_t)bins;
    for (int i = 0; i < n - 1; ++i) {
        const vm_float_t s = (eigenvalues[i + 1] - eigenvalues[i]) / mean;
        if (!(s >= s_min) || !(s <= s_max)) {
            continue;
        }
        const vm_float_t scaled = (s - s_min) / width;
        int bin;
        if (!(scaled >= VM_F(0.0))) {
            continue;
        }
        if (!(scaled < bin_count)) {
            bin = bins - 1;
        } else {
            bin = (int)scaled;
            if (bin < 0 || bin >= bins) {
                bin = bins - 1;
            }
        }
        hist[bin] += VM_F(1.0);
    }

    return true;
}

vm_float_t vm_pair_correlation(const vm_float_t *eigenvalues, const int n,
                               const vm_float_t s)
{
    if (!isfinite(s) || !(s >= VM_F(0.0))) {
        return spacing_nan();
    }

    vm_float_t mean = VM_F(0.0);
    if (!gaps_mean(eigenvalues, n, &mean) || !(mean > VM_F(0.0))) {
        return spacing_nan();
    }

    const vm_float_t lo = s - VM_F(0.25);
    const vm_float_t hi = s + VM_F(0.25);
    uint64_t count = 0;
    for (int i = 0; i < n; ++i) {
        const vm_float_t origin = eigenvalues[i];
        for (int j = i + 1; j < n; ++j) {
            const vm_float_t dist = (eigenvalues[j] - origin) / mean;
            if (dist >= hi) {
                break;
            }
            if (dist >= lo) {
                count += 1u;
            }
        }
    }

    return (vm_float_t)count / ((vm_float_t)n * VM_F(0.5));
}
