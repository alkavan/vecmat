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
 * @brief Integer minimum.
 *
 * @param a First value.
 * @param b Second value.
 *
 * @return The smaller of `a` and `b`.
 */
static int min_int(const int a, const int b)
{
    return a < b ? a : b;
}

/**
 * @brief Ensure `m` is `rows` x `cols`, zeroed.
 *
 * Reuses the buffer when the size already matches.
 *
 * @param m Matrix to resize.
 * @param rows Desired rows.
 * @param cols Desired columns.
 *
 * @return True if `m->data` is valid.
 */
static bool mat_resize(vm_mat *m, const int rows, const int cols)
{
    if (m && m->data && m->rows == rows && m->cols == cols) {
        vm_mat_zero(m);
        return true;
    }
    vm_mat_free(m);
    *m = vm_mat_alloc(rows, cols);
    return m->data != NULL;
}

/**
 * @brief Euclidean norm of column `c` from row `r0` downward.
 *
 * @param A Matrix.
 * @param r0 First row of the slice.
 * @param c Column index.
 *
 * @return 2-norm of the slice.
 */
static vm_float_t householder_norm(const vm_mat *A, const int r0, const int c)
{
    vm_float_t s = VM_F(0.0);
    for (int r = r0; r < A->rows; ++r) {
        const vm_float_t v = *mat_at(A, r, c);
        s += v * v;
    }
    return VECMAT_SQRT(s);
}

/**
 * @brief Apply the k-th stored Householder reflector to rows k:m of a panel.
 *
 * `n_cols` consecutive columns starting at `c0` are updated in place.
 *
 * @param M Panel being updated (may alias `QR`).
 * @param QR Factored matrix holding Householder vectors below the diagonal.
 * @param tau Householder scale for column `k`.
 * @param k Reflector index.
 * @param c0 First column of the panel.
 * @param n_cols Number of columns to update.
 */
static void apply_householder(const vm_mat *M, const vm_mat *QR, const vm_float_t tau,
                                 const int k, const int c0, const int n_cols)
{
    if (tau == VM_F(0.0)) {
        return;
    }
    const int rest = QR->rows - k - 1;
    const vm_float_t *v = mat_at(QR, k + 1, k);
    for (int j = 0; j < n_cols; ++j) {
        const int c = c0 + j;
        vm_float_t *col = mat_at(M, k, c);
        /* v[0] is implicit 1; the stored tail is QR[k+1:, k]. */
        const vm_float_t dot = col[0] + vm_dot(v, col + 1, rest);
        const vm_float_t w = tau * dot;
        col[0] -= w;
        vm_axpy(col + 1, -w, v, rest);
    }
}

/**
 * @brief Unblocked Householder QR of panel columns `[k0, k0+jb)`.
 *
 * Reflectors are applied only inside the panel. The trailing columns are
 * updated later with the compact WY block reflector.
 *
 * @param A Matrix.
 * @param tau Householder scales.
 * @param k0 Panel start.
 * @param jb Panel width.
 * @param tol Scale-aware cutoff.
 */
static void qr_factor_panel(vm_mat *A, vm_float_t *tau, const int k0, const int jb,
                            const vm_float_t tol)
{
    const int m = A->rows;
    const int k_end = k0 + jb;
    for (int k = k0; k < k_end; ++k) {
        const vm_float_t nrm = householder_norm(A, k, k);
        const vm_float_t akk = *mat_at(A, k, k);
        if (nrm <= tol) {
            tau[k] = VM_F(0.0);
            continue;
        }

        const vm_float_t beta = -VECMAT_COPYSIGN(nrm, akk);
        tau[k] = (beta - akk) / beta;
        const vm_float_t scale = VM_F(1.0) / (akk - beta);
        for (int r = k + 1; r < m; ++r) {
            *mat_at(A, r, k) *= scale;
        }
        *mat_at(A, k, k) = beta;

        if (k + 1 < k_end) {
            apply_householder(A, A, tau[k], k, k + 1, k_end - (k + 1));
        }
    }
}

bool vm_qr_factor(vm_mat *A, vm_float_t *tau)
{
    if (!A || !A->data || !tau || A->rows <= 0 || A->cols <= 0) {
        return false;
    }

    const int m = A->rows;
    const int n = A->cols;
    const int k_max = min_int(m, n);
    const vm_float_t tol = factor_tol(mat_max_abs(A), k_max);

    if (k_max <= 128) {
        for (int k = 0; k < k_max; ++k) {
            const vm_float_t nrm = householder_norm(A, k, k);
            const vm_float_t akk = *mat_at(A, k, k);
            if (nrm <= tol) {
                tau[k] = VM_F(0.0);
                continue;
            }

            const vm_float_t beta = -VECMAT_COPYSIGN(nrm, akk);
            tau[k] = (beta - akk) / beta;
            const vm_float_t scale = VM_F(1.0) / (akk - beta);
            for (int r = k + 1; r < m; ++r) {
                *mat_at(A, r, k) *= scale;
            }
            *mat_at(A, k, k) = beta;

            if (k + 1 < n) {
                apply_householder(A, A, tau[k], k, k + 1, n - (k + 1));
            }
        }

        return true;
    }

    enum { QR_NB_MAX = 64 };
    const int nb = (k_max <= 384) ? 32 : QR_NB_MAX;
    vm_float_t T[QR_NB_MAX * QR_NB_MAX];
    vm_float_t *W = (vm_float_t *)malloc((size_t)nb * (size_t)n * sizeof(vm_float_t));
    if (!W) {
        for (int k = 0; k < k_max; ++k) {
            const vm_float_t nrm = householder_norm(A, k, k);
            const vm_float_t akk = *mat_at(A, k, k);
            if (nrm <= tol) {
                tau[k] = VM_F(0.0);
                continue;
            }

            const vm_float_t beta = -VECMAT_COPYSIGN(nrm, akk);
            tau[k] = (beta - akk) / beta;
            const vm_float_t scale = VM_F(1.0) / (akk - beta);
            for (int r = k + 1; r < m; ++r) {
                *mat_at(A, r, k) *= scale;
            }
            *mat_at(A, k, k) = beta;

            if (k + 1 < n) {
                apply_householder(A, A, tau[k], k, k + 1, n - (k + 1));
            }
        }

        return true;
    }

    for (int k = 0; k < k_max; k += nb) {
        const int jb = min_int(nb, k_max - k);
        qr_factor_panel(A, tau, k, jb, tol);

        const int trail = n - k - jb;
        if (trail <= 0) {
            break;
        }

        for (int i = 0; i < jb; ++i) {
            vm_float_t *ti = T + (size_t)i * (size_t)jb;
            const vm_float_t tau_i = tau[k + i];
            if (tau_i == VM_F(0.0)) {
                for (int r = 0; r <= i; ++r) {
                    ti[r] = VM_F(0.0);
                }
                continue;
            }
            const int rest = m - (k + i) - 1;
            const vm_float_t *vi_tail = mat_at(A, k + i + 1, k + i);
            for (int r = 0; r < i; ++r) {
                vm_float_t dot = *mat_at(A, k + i, k + r);
                if (rest > 0) {
                    dot += vm_dot(mat_at(A, k + i + 1, k + r), vi_tail, rest);
                }
                ti[r] = -tau_i * dot;
            }
            for (int r = 0; r < i; ++r) {
                vm_float_t s = T[(size_t)r * (size_t)jb + (size_t)r] * ti[r];
                for (int c = r + 1; c < i; ++c) {
                    s += T[(size_t)c * (size_t)jb + (size_t)r] * ti[c];
                }
                ti[r] = s;
            }
            ti[i] = tau_i;
            for (int r = i + 1; r < jb; ++r) {
                ti[r] = VM_F(0.0);
            }
        }

        const int rows_below = m - k - jb;
        for (int c = 0; c < trail; ++c) {
            const vm_float_t *a12 = mat_at(A, k, k + jb + c);
            vm_float_t *wc = W + (size_t)c * (size_t)jb;
            for (int r = 0; r < jb; ++r) {
                vm_float_t s = a12[r];
                const vm_float_t *v1r = mat_at(A, k, k + r);
                for (int p = r + 1; p < jb; ++p) {
                    s += v1r[p] * a12[p];
                }
                wc[r] = s;
            }
        }

        if (rows_below > 0) {
            vm_gemm(W, jb,
                    mat_at(A, k + jb, k), m,
                    mat_at(A, k + jb, k + jb), m,
                    jb, trail, rows_below,
                    VM_F(1.0), VM_F(1.0), true, false, VM_LAYOUT_COL_MAJOR);
        }

        for (int c = 0; c < trail; ++c) {
            vm_float_t *wc = W + (size_t)c * (size_t)jb;
            for (int r = jb - 1; r >= 0; --r) {
                const vm_float_t *tr = T + (size_t)r * (size_t)jb;
                vm_float_t s = tr[r] * wc[r];
                for (int p = 0; p < r; ++p) {
                    s += tr[p] * wc[p];
                }
                wc[r] = s;
            }
        }

        if (rows_below > 0) {
            vm_gemm(mat_at(A, k + jb, k + jb), m,
                    mat_at(A, k + jb, k), m,
                    W, jb,
                    rows_below, trail, jb,
                    VM_F(-1.0), VM_F(1.0), false, false, VM_LAYOUT_COL_MAJOR);
        }

        for (int c = 0; c < trail; ++c) {
            vm_float_t *a12 = mat_at(A, k, k + jb + c);
            const vm_float_t *wc = W + (size_t)c * (size_t)jb;
            for (int r = 0; r < jb; ++r) {
                const vm_float_t wr = wc[r];
                a12[r] -= wr;
                const vm_float_t *v1r = mat_at(A, k, k + r);
                for (int p = r + 1; p < jb; ++p) {
                    a12[p] -= v1r[p] * wr;
                }
            }
        }
    }

    free(W);
    return true;
}

bool vm_qr_unpack(vm_mat *Q, vm_mat *R, const vm_mat *QR, const vm_float_t *tau)
{
    if (!Q || !R || !QR || !QR->data || !tau) {
        return false;
    }

    const int m = QR->rows;
    const int n = QR->cols;
    const int k = min_int(m, n);

    if (!mat_resize(Q, m, k) || !mat_resize(R, k, n)) {
        return false;
    }

    for (int j = 0; j < k; ++j) {
        vm_mat_set(Q, j, j, VM_F(1.0));
    }

    for (int i = k - 1; i >= 0; --i) {
        apply_householder(Q, QR, tau[i], i, 0, k);
    }

    for (int c = 0; c < n; ++c) {
        const int rmax = min_int(c + 1, k);
        for (int r = 0; r < rmax; ++r) {
            vm_mat_set(R, r, c, *mat_at(QR, r, c));
        }
    }
    return true;
}

bool vm_qr_solve(const vm_mat *QR, const vm_float_t *tau, const vm_float_t *b, vm_float_t *x)
{
    if (!QR || !QR->data || !tau || !b || !x || QR->rows < QR->cols) {
        return false;
    }

    const int m = QR->rows;
    const int n = QR->cols;
    vm_float_t r_diag_max = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        const vm_float_t a = VECMAT_FABS(*mat_at(QR, i, i));
        if (a > r_diag_max) {
            r_diag_max = a;
        }
    }
    const vm_float_t tol = factor_tol(r_diag_max, n);
    vm_float_t *y = (vm_float_t *)malloc((size_t)m * sizeof(vm_float_t));
    if (!y) {
        return false;
    }
    for (int i = 0; i < m; ++i) {
        y[i] = b[i];
    }

    /* y <- Q^T b, applied as the same reflectors in forward order. */
    for (int k = 0; k < n; ++k) {
        if (tau[k] == VM_F(0.0)) {
            continue;
        }
        const int rest = m - k - 1;
        const vm_float_t *v = mat_at(QR, k + 1, k);
        const vm_float_t dot = y[k] + vm_dot(v, y + k + 1, rest);
        const vm_float_t w = tau[k] * dot;
        y[k] -= w;
        vm_axpy(y + k + 1, -w, v, rest);
    }

    for (int i = n - 1; i >= 0; --i) {
        vm_float_t s = y[i];
        for (int j = i + 1; j < n; ++j) {
            s -= *mat_at(QR, i, j) * x[j];
        }
        const vm_float_t rii = *mat_at(QR, i, i);
        if (VECMAT_FABS(rii) <= tol) {
            free(y);
            return false;
        }
        x[i] = s / rii;
    }

    free(y);
    return true;
}
