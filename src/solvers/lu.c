// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdlib.h>
#include <vecmat.h>

/**
 * @brief Column-major element pointer `data[r + c * rows]`.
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

/**
 * @brief Largest absolute entry of `m`.
 * @param m Matrix.
 * @return Max |m_ij|, or 0 if empty.
 */
static vm_float_t mat_max_abs(const vm_mat *m)
{
    vm_float_t s = VM_F(0.0);
    const int n = m->rows * m->cols;
    for (int i = 0; i < n; ++i) {
        const vm_float_t a = VECMAT_FABS(m->data[i]);
        if (a > s) {
            s = a;
        }
    }
    return s;
}

/**
 * @brief Scale-aware cutoff `n * eps * scale` (at least `eps`).
 *
 * @param scale Typical magnitude of the matrix.
 * @param n Matrix order (clamped to at least 1).
 *
 * @return Factorization / rank tolerance.
 */
static vm_float_t factor_tol(const vm_float_t scale, const int n)
{
    if (scale <= VM_F(0.0)) {
        return VECMAT_EPSILON;
    }
    const int dim = (n > 1) ? n : 1;
    return VECMAT_EPSILON * (vm_float_t)dim * scale;
}

/**
 * @brief Orders below this stay on the unblocked column-axpy path.
 */
enum {
    VM_LU_UNBLOCKED_MAX = 32,
    VM_LU_NB = 64
};

/**
 * @brief `y += alpha * x` for a column segment.
 *
 * Segments shorter than 32 stay on an inline loop. A `vm_axpy` call plus
 * SIMD dispatch costs more than the arithmetic there, which is the whole
 * trailing update of a tiny factorization.
 *
 * @param y Output segment.
 * @param alpha Scale on `x`.
 * @param x Input segment.
 * @param n Segment length.
 */
static void lu_axpy(vm_float_t *y, const vm_float_t alpha, const vm_float_t *x, const int n)
{
    if (n < 32) {
        for (int i = 0; i < n; ++i) {
            const vm_float_t term = alpha * x[i];
            y[i] = y[i] + term;
        }
        return;
    }
    vm_axpy(y, alpha, x, n);
}

/**
 * @brief Swap rows `r1` and `r2` over columns `[c0, c1)`.
 *
 * @param A Matrix.
 * @param r1 First row.
 * @param r2 Second row.
 * @param c0 First column (inclusive).
 * @param c1 Last column (exclusive).
 */
static void lu_swap_rows(const vm_mat *A, const int r1, const int r2, const int c0, const int c1)
{
    if (r1 == r2) {
        return;
    }
    for (int j = c0; j < c1; ++j) {
        const vm_float_t tmp = *mat_at(A, r1, j);
        *mat_at(A, r1, j) = *mat_at(A, r2, j);
        *mat_at(A, r2, j) = tmp;
    }
}

/**
 * @brief Record a row interchange in `pivot` and flip `sgn`.
 *
 * @param pivot Row permutation.
 * @param sgn Permutation sign, updated in place.
 * @param k Current pivot row.
 * @param piv Chosen pivot row.
 */
static void lu_apply_pivot_index(int *pivot, int *sgn, const int k, const int piv)
{
    const int tp = pivot[k];
    pivot[k] = pivot[piv];
    pivot[piv] = tp;
    *sgn = -*sgn;
}

/**
 * @brief Unblocked right-looking LU with partial pivoting.
 *
 * Used for `n` below `VM_LU_UNBLOCKED_MAX`. Each trailing rank-1 update is
 * one column axpy per remaining column.
 *
 * @param A Square matrix, overwritten with L and U.
 * @param pivot Row permutation; length `A->rows`.
 * @param sgn Permutation sign, updated in place.
 * @param tol Scale-aware singularity cutoff.
 *
 * @return True on success.
 */
static bool lu_factor_unblocked(const vm_mat *A, int *pivot, int *sgn, const vm_float_t tol)
{
    const int n = A->rows;

    for (int k = 0; k < n; ++k) {
        int piv = k;
        vm_float_t max_abs = VECMAT_FABS(*mat_at(A, k, k));
        for (int i = k + 1; i < n; ++i) {
            const vm_float_t a = VECMAT_FABS(*mat_at(A, i, k));
            if (a > max_abs) {
                max_abs = a;
                piv = i;
            }
        }
        if (max_abs <= tol) {
            return false;
        }
        if (piv != k) {
            lu_swap_rows(A, k, piv, 0, n);
            lu_apply_pivot_index(pivot, sgn, k, piv);
        }

        const vm_float_t akk = *mat_at(A, k, k);
        for (int i = k + 1; i < n; ++i) {
            *mat_at(A, i, k) /= akk;
        }
        if (n <= 4) {
            /* Row update: for n=4 the column segments are length 1..3. */
            for (int i = k + 1; i < n; ++i) {
                const vm_float_t lik = *mat_at(A, i, k);
                for (int j = k + 1; j < n; ++j) {
                    *mat_at(A, i, j) -= lik * *mat_at(A, k, j);
                }
            }
        } else if (k + 1 < n) {
            for (int j = k + 1; j < n; ++j) {
                lu_axpy(mat_at(A, k + 1, j), -*mat_at(A, k, j),
                        mat_at(A, k + 1, k), n - k - 1);
            }
        }
    }
    return true;
}

/**
 * @brief Factor panel columns `[k, k+jb)` with swaps kept inside the panel.
 *
 * Pivot search still walks the remaining column. `pan_piv[i]` is the row that
 * was swapped with `k+i`. Multipliers and the panel trailing update stay
 * inside columns `[k, k+jb)`.
 *
 * @param A Square matrix.
 * @param pivot Row permutation.
 * @param sgn Permutation sign, updated in place.
 * @param tol Scale-aware singularity cutoff.
 * @param k Panel start column / row.
 * @param jb Panel width.
 * @param pan_piv Panel pivot rows; length `jb`.
 *
 * @return True on success.
 */
static bool lu_factor_panel(const vm_mat *A, int *pivot, int *sgn, const vm_float_t tol,
                            const int k, const int jb, int *pan_piv)
{
    const int n = A->rows;
    const int k_end = k + jb;

    for (int j = k; j < k_end; ++j) {
        int piv = j;
        vm_float_t max_abs = VECMAT_FABS(*mat_at(A, j, j));
        for (int i = j + 1; i < n; ++i) {
            const vm_float_t a = VECMAT_FABS(*mat_at(A, i, j));
            if (a > max_abs) {
                max_abs = a;
                piv = i;
            }
        }
        if (max_abs <= tol) {
            return false;
        }

        pan_piv[j - k] = piv;
        if (piv != j) {
            lu_swap_rows(A, j, piv, k, k_end);
            lu_apply_pivot_index(pivot, sgn, j, piv);
        }

        const vm_float_t ajj = *mat_at(A, j, j);
        for (int i = j + 1; i < n; ++i) {
            *mat_at(A, i, j) /= ajj;
        }
        if (j + 1 < k_end) {
            for (int c = j + 1; c < k_end; ++c) {
                lu_axpy(mat_at(A, j + 1, c), -*mat_at(A, j, c),
                        mat_at(A, j + 1, j), n - j - 1);
            }
        }
    }
    return true;
}

/**
 * @brief Apply panel row swaps to columns outside `[k, k+jb)`.
 *
 * @param A Square matrix.
 * @param k Panel start column / row.
 * @param jb Panel width.
 * @param pan_piv Panel pivot rows; length `jb`.
 */
static void lu_apply_panel_swaps(const vm_mat *A, const int k, const int jb, const int *pan_piv)
{
    const int n = A->rows;
    const int k_end = k + jb;

    for (int i = 0; i < jb; ++i) {
        const int row = k + i;
        const int piv = pan_piv[i];
        if (piv != row) {
            if (k > 0) {
                lu_swap_rows(A, row, piv, 0, k);
            }
            if (k_end < n) {
                lu_swap_rows(A, row, piv, k_end, n);
            }
        }
    }
}

/**
 * @brief Solve `L11 * U12 = A12` in place for a unit-lower panel.
 *
 * Private right-looking loop: one column axpy per panel column. `L11` is
 * the `jb` x `jb` unit-lower block at `(k, k)`.
 *
 * @param A Square matrix.
 * @param k Panel start column / row.
 * @param jb Panel width.
 */
static void lu_panel_solve(const vm_mat *A, const int k, const int jb)
{
    const int n = A->rows;
    const int k_end = k + jb;

    for (int j = k_end; j < n; ++j) {
        for (int i = 0; i < jb; ++i) {
            if (i + 1 < jb) {
                lu_axpy(mat_at(A, k + i + 1, j), -*mat_at(A, k + i, j),
                        mat_at(A, k + i + 1, k + i), jb - i - 1);
            }
        }
    }
}

/**
 * @brief Right-looking blocked LU with a trailing `vm_gemm` update.
 *
 * @param A Square matrix, overwritten with L and U.
 * @param pivot Row permutation; length `A->rows`.
 * @param sgn Permutation sign, updated in place.
 * @param tol Scale-aware singularity cutoff.
 *
 * @return True on success.
 */
static bool lu_factor_blocked(const vm_mat *A, int *pivot, int *sgn, const vm_float_t tol)
{
    const int n = A->rows;
    int pan_piv[VM_LU_NB];

    for (int k = 0; k < n; k += VM_LU_NB) {
        const int jb = (n - k < VM_LU_NB) ? (n - k) : VM_LU_NB;
        if (!lu_factor_panel(A, pivot, sgn, tol, k, jb, pan_piv)) {
            return false;
        }
        lu_apply_panel_swaps(A, k, jb, pan_piv);

        const int trail = n - k - jb;
        if (trail > 0) {
            lu_panel_solve(A, k, jb);
            vm_gemm(mat_at(A, k + jb, k + jb), n,
                    mat_at(A, k + jb, k), n,
                    mat_at(A, k, k + jb), n,
                    trail, trail, jb,
                    VM_F(-1.0), VM_F(1.0), false, false, VM_LAYOUT_COL_MAJOR);
        }
    }
    return true;
}

bool vm_lu_factor(vm_mat *A, int *pivot, int *sign)
{
    if (!A || !A->data || !pivot || A->rows <= 0 || A->rows != A->cols) {
        return false;
    }

    const int n = A->rows;
    int sgn = 1;
    const vm_float_t tol = factor_tol(mat_max_abs(A), n);

    for (int i = 0; i < n; ++i) {
        pivot[i] = i;
    }

    const bool ok = (n < VM_LU_UNBLOCKED_MAX)
        ? lu_factor_unblocked(A, pivot, &sgn, tol)
        : lu_factor_blocked(A, pivot, &sgn, tol);
    if (!ok) {
        return false;
    }

    if (sign) {
        *sign = sgn;
    }
    return true;
}

bool vm_lu_solve(const vm_mat *LU, const int *pivot, const vm_float_t *b, vm_float_t *x)
{
    if (!LU || !LU->data || !pivot || !b || !x || LU->rows != LU->cols) {
        return false;
    }

    const int n = LU->rows;
    vm_float_t u_scale = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        const vm_float_t a = VECMAT_FABS(*mat_at(LU, i, i));
        if (a > u_scale) {
            u_scale = a;
        }
    }
    const vm_float_t tol = factor_tol(u_scale, n);
    for (int i = 0; i < n; ++i) {
        x[i] = b[pivot[i]];
    }

    for (int j = 0; j < n; ++j) {
        if (j + 1 < n) {
            lu_axpy(x + j + 1, -x[j], mat_at(LU, j + 1, j), n - j - 1);
        }
    }

    for (int j = n - 1; j >= 0; --j) {
        const vm_float_t ujj = *mat_at(LU, j, j);
        if (VECMAT_FABS(ujj) <= tol) {
            return false;
        }
        x[j] /= ujj;
        if (j > 0) {
            lu_axpy(x, -x[j], mat_at(LU, 0, j), j);
        }
    }
    return true;
}

vm_float_t vm_mat_det(const vm_mat *A)
{
    if (!A || !A->data || A->rows != A->cols || A->rows <= 0) {
        return VM_F(0.0);
    }

    vm_mat lu = { 0 };
    if (!vm_mat_copy(&lu, A)) {
        return VM_F(0.0);
    }

    int *pivot = (int *)malloc((size_t)lu.rows * sizeof(int));
    if (!pivot) {
        vm_mat_free(&lu);
        return VM_F(0.0);
    }

    int sign = 1;
    vm_float_t det = VM_F(0.0);
    if (vm_lu_factor(&lu, pivot, &sign)) {
        det = (vm_float_t)sign;
        for (int i = 0; i < lu.rows; ++i) {
            det *= *mat_at(&lu, i, i);
        }
    }

    free(pivot);
    vm_mat_free(&lu);
    return det;
}

bool vm_mat_inverse(vm_mat *out, const vm_mat *A)
{
    if (!out || !A || !A->data || A->rows != A->cols || A->rows <= 0) {
        return false;
    }

    vm_mat lu = { 0 };
    if (!vm_mat_copy(&lu, A)) {
        return false;
    }

    const int n = A->rows;
    int *pivot = (int *)malloc((size_t)n * sizeof(int));
    vm_float_t *b = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *x = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    if (!pivot || !b || !x) {
        free(pivot);
        free(b);
        free(x);
        vm_mat_free(&lu);
        return false;
    }

    if (!vm_lu_factor(&lu, pivot, NULL)) {
        free(pivot);
        free(b);
        free(x);
        vm_mat_free(&lu);
        return false;
    }

    if (!out->data || out->rows != n || out->cols != n) {
        vm_mat_free(out);
        *out = vm_mat_alloc(n, n);
        if (!out->data) {
            free(pivot);
            free(b);
            free(x);
            vm_mat_free(&lu);
            return false;
        }
    }

    for (int col = 0; col < n; ++col) {
        for (int i = 0; i < n; ++i) {
            b[i] = (i == col) ? VM_F(1.0) : VM_F(0.0);
        }
        if (!vm_lu_solve(&lu, pivot, b, x)) {
            free(pivot);
            free(b);
            free(x);
            vm_mat_free(&lu);
            return false;
        }
        for (int i = 0; i < n; ++i) {
            vm_mat_set(out, i, col, x[i]);
        }
    }

    free(pivot);
    free(b);
    free(x);
    vm_mat_free(&lu);
    return true;
}
