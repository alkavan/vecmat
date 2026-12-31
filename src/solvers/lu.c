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

/**
 * @brief Invert the upper-triangular block `A[j0:j0+m, j0:j0+m]` in place.
 *
 * @param A Factored matrix; leading dimension `A->rows`.
 * @param j0 First row and column of the block.
 * @param m Block order.
 * @param tol Diagonal singularity cutoff.
 *
 * @return True on success.
 */
static bool trtri_upper_unblocked(const vm_mat *A, const int j0, const int m, const vm_float_t tol)
{
    for (int j = 0; j < m; ++j) {
        vm_float_t *col_j = mat_at(A, j0, j0 + j);
        const vm_float_t ujj = col_j[j];
        if (VECMAT_FABS(ujj) <= tol) {
            return false;
        }
        const vm_float_t inv_ujj = VM_F(1.0) / ujj;
        col_j[j] = inv_ujj;
        if (j > 0) {
            for (int k = 0; k < j; ++k) {
                const vm_float_t t = col_j[k];
                const vm_float_t *col_k = mat_at(A, j0, j0 + k);
                vm_axpy(col_j, t, col_k, k);
                col_j[k] = t * col_k[k];
            }
            vm_scal(col_j, -inv_ujj, j);
        }
    }
    return true;
}

/**
 * @brief Invert the upper triangle of a factored LU matrix in place.
 *
 * @param A Factored matrix; `U` is on and above the diagonal.
 * @param tol Diagonal singularity cutoff.
 *
 * @return True on success.
 */
static bool trtri_upper_blocked(const vm_mat *A, const vm_float_t tol)
{
    const int n = A->rows;
    if (n <= 32) {
        return trtri_upper_unblocked(A, 0, n, tol);
    }

    enum { TRTRI_NB = 64 };
    for (int j = 0; j < n; j += TRTRI_NB) {
        const int jb = (n - j < TRTRI_NB) ? (n - j) : TRTRI_NB;
        if (j > 0) {
            for (int k = 0; k < j; k += TRTRI_NB) {
                const int kb = (j - k < TRTRI_NB) ? (j - k) : TRTRI_NB;
                if (k > 0) {
                    vm_gemm(mat_at(A, 0, j), n,
                            mat_at(A, 0, k), n,
                            mat_at(A, k, j), n,
                            k, jb, kb,
                            VM_F(1.0), VM_F(1.0), false, false, VM_LAYOUT_COL_MAJOR);
                }
                for (int col = 0; col < jb; ++col) {
                    vm_float_t *cptr = mat_at(A, k, j + col);
                    for (int r = 0; r < kb; ++r) {
                        const vm_float_t t = cptr[r];
                        vm_axpy(cptr, t, mat_at(A, k, k + r), r);
                        cptr[r] = t * *mat_at(A, k + r, k + r);
                    }
                }
            }
            for (int c = 0; c < jb; ++c) {
                const vm_float_t ujj = *mat_at(A, j + c, j + c);
                if (VECMAT_FABS(ujj) <= tol) {
                    return false;
                }
                vm_float_t *col_c = mat_at(A, 0, j + c);
                vm_scal(col_c, -VM_F(1.0) / ujj, j);
                for (int r = c + 1; r < jb; ++r) {
                    vm_axpy(mat_at(A, 0, j + r), *mat_at(A, j + c, j + r), col_c, j);
                }
            }
        }
        if (!trtri_upper_unblocked(A, j, jb, tol)) {
            return false;
        }
    }
    return true;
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
    if (!pivot) {
        vm_mat_free(&lu);
        return false;
    }

    if (!vm_lu_factor(&lu, pivot, NULL)) {
        free(pivot);
        vm_mat_free(&lu);
        return false;
    }

    vm_float_t u_scale = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        const vm_float_t a = VECMAT_FABS(*mat_at(&lu, i, i));
        if (a > u_scale) {
            u_scale = a;
        }
    }
    const vm_float_t tol = factor_tol(u_scale, n);

    if (!trtri_upper_blocked(&lu, tol)) {
        free(pivot);
        vm_mat_free(&lu);
        return false;
    }

    enum { INV_NB = 64 };
    const int nb = (n <= 32) ? n : INV_NB;
    vm_float_t *work = (vm_float_t *)malloc((size_t)n * (size_t)nb * sizeof(vm_float_t));
    if (!work) {
        free(pivot);
        vm_mat_free(&lu);
        return false;
    }

    /* Y * L = U^{-1}, walking panels from the bottom right. */
    const int j_start = ((n - 1) / nb) * nb;
    for (int j = j_start; j >= 0; j -= nb) {
        const int jb = (n - j < nb) ? (n - j) : nb;
        const int rows_l = n - j;

        for (int c = 0; c < jb; ++c) {
            vm_float_t *col = mat_at(&lu, j, j + c);
            vm_float_t *wcol = work + (size_t)c * (size_t)rows_l;
            for (int r = c + 1; r < rows_l; ++r) {
                wcol[r] = col[r];
                col[r] = VM_F(0.0);
            }
        }

        const int trail = n - j - jb;
        if (trail > 0) {
            vm_gemm(mat_at(&lu, 0, j), n,
                    mat_at(&lu, 0, j + jb), n,
                    work + jb, rows_l,
                    n, jb, trail,
                    VM_F(-1.0), VM_F(1.0), false, false, VM_LAYOUT_COL_MAJOR);
        }

        for (int c = jb - 1; c >= 0; --c) {
            const vm_float_t *col_c = mat_at(&lu, 0, j + c);
            for (int k = 0; k < c; ++k) {
                vm_axpy(mat_at(&lu, 0, j + k),
                        -work[(size_t)k * (size_t)rows_l + (size_t)c],
                        col_c, n);
            }
        }
    }

    free(work);

    if (!out->data || out->rows != n || out->cols != n) {
        vm_mat_free(out);
        *out = vm_mat_alloc(n, n);
        if (!out->data) {
            free(pivot);
            vm_mat_free(&lu);
            return false;
        }
    }

    /* PA = LU, so A^{-1} = (LU)^{-1} P. Column k of LU^{-1} lands in column pivot[k]. */
    for (int k = 0; k < n; ++k) {
        vm_copy(mat_at(out, 0, pivot[k]), mat_at(&lu, 0, k), n);
    }

    free(pivot);
    vm_mat_free(&lu);
    return true;
}
