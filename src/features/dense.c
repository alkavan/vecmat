// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stdlib.h>
#include <string.h>
#include <vecmat.h>

/**
 * @brief Returns a pointer to the element at the specified row and column
 * in the matrix.
 *
 * The matrix is stored in column-major order.
 *
 * @param m pointer to the matrix
 * @param r row index
 * @param c column index
 *
 * @return pointer to the matrix element at (r, c)
 */
static vm_float_t *mat_at(const vm_mat *m, const int r, const int c)
{
    return &m->data[r + c * m->rows];
}

vm_mat vm_mat_alloc(const int rows, const int cols)
{
    vm_mat m = { .rows = 0, .cols = 0, .data = NULL };
    if (rows <= 0 || cols <= 0) {
        return m;
    }
    m.data = (vm_float_t *)calloc((size_t)rows * (size_t)cols, sizeof(vm_float_t));
    if (!m.data) {
        return m;
    }
    m.rows = rows;
    m.cols = cols;
    return m;
}

void vm_mat_free(vm_mat *m)
{
    if (!m) {
        return;
    }
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

void vm_mat_zero(vm_mat *m)
{
    if (!m || !m->data) {
        return;
    }
    memset(m->data, 0, (size_t)m->rows * (size_t)m->cols * sizeof(vm_float_t));
}

vm_float_t vm_mat_get(const vm_mat *m, const int r, const int c)
{
    if (!m || !m->data || r < 0 || c < 0 || r >= m->rows || c >= m->cols) {
        return VM_F(0.0);
    }
    return *mat_at(m, r, c);
}

void vm_mat_set(vm_mat *m, const int r, const int c, const vm_float_t v)
{
    if (!m || !m->data || r < 0 || c < 0 || r >= m->rows || c >= m->cols) {
        return;
    }
    *mat_at(m, r, c) = v;
}

bool vm_mat_copy(vm_mat *dst, const vm_mat *src)
{
    if (!dst || !src || !src->data) {
        return false;
    }
    if (!dst->data || dst->rows != src->rows || dst->cols != src->cols) {
        vm_mat_free(dst);
        *dst = vm_mat_alloc(src->rows, src->cols);
        if (!dst->data) {
            return false;
        }
    }
    memcpy(dst->data, src->data, (size_t)src->rows * (size_t)src->cols * sizeof(vm_float_t));
    return true;
}

bool vm_tridiag_solve(const int n, const vm_float_t *sub, const vm_float_t *diag,
                      const vm_float_t *super, const vm_float_t *b, vm_float_t *x)
{
    if (n <= 0 || !diag || !b || !x) {
        return false;
    }

    if (n > 1 && (!sub || !super)) {
        return false;
    }

    vm_float_t scale = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        const vm_float_t a = VECMAT_FABS(diag[i]);
        if (a > scale) {
            scale = a;
        }
    }

    const vm_float_t tol = (scale > VM_F(0.0))
        ? VECMAT_EPSILON * (vm_float_t)n * scale
        : VECMAT_EPSILON;

    vm_float_t *cp = NULL;
    if (n > 1) {
        cp = (vm_float_t *)malloc((size_t)(n - 1) * sizeof(vm_float_t));
        if (!cp) {
            return false;
        }
    }

    if (x != b) {
        memcpy(x, b, (size_t)n * sizeof(vm_float_t));
    }

    vm_float_t denom = diag[0];
    if (VECMAT_FABS(denom) <= tol) {
        free(cp);
        return false;
    }

    if (n > 1) {
        cp[0] = super[0] / denom;
    }
    x[0] = x[0] / denom;

    for (int i = 1; i < n; ++i) {
        denom = diag[i] - sub[i - 1] * cp[i - 1];
        if (VECMAT_FABS(denom) <= tol) {
            free(cp);
            return false;
        }
        if (i + 1 < n) {
            cp[i] = super[i] / denom;
        }
        x[i] = (x[i] - sub[i - 1] * x[i - 1]) / denom;
    }

    for (int i = n - 2; i >= 0; --i) {
        x[i] -= cp[i] * x[i + 1];
    }

    free(cp);
    return true;
}

/**
 * @brief Packed-band index of A(i, j).
 *
 * @param ldab Leading dimension `kl + ku + 1`.
 * @param ku Superdiagonals.
 * @param i Row.
 * @param j Column.
 *
 * @return Offset into the packed band.
 */
static int band_at(const int ldab, const int ku, const int i, const int j)
{
    return j * ldab + (ku + i - j);
}

bool vm_band_solve(const int n, const int kl, const int ku, const vm_float_t *ab,
                   const vm_float_t *b, vm_float_t *x)
{
    if (n <= 0 || kl < 0 || ku < 0 || kl >= n || ku >= n || !ab || !b || !x) {
        return false;
    }

    const int ldab = kl + ku + 1;
    vm_float_t scale = VM_F(0.0);
    for (int j = 0; j < n; ++j) {
        const vm_float_t a = VECMAT_FABS(ab[band_at(ldab, ku, j, j)]);
        if (a > scale) {
            scale = a;
        }
    }

    const vm_float_t tol = (scale > VM_F(0.0))
        ? VECMAT_EPSILON * (vm_float_t)n * scale
        : VECMAT_EPSILON;

    vm_float_t *fact = (vm_float_t *)malloc((size_t)ldab * (size_t)n * sizeof(vm_float_t));
    if (!fact) {
        return false;
    }
    memcpy(fact, ab, (size_t)ldab * (size_t)n * sizeof(vm_float_t));

    if (x != b) {
        memcpy(x, b, (size_t)n * sizeof(vm_float_t));
    }

    for (int k = 0; k < n; ++k) {
        const vm_float_t akk = fact[band_at(ldab, ku, k, k)];
        if (VECMAT_FABS(akk) <= tol) {
            free(fact);
            return false;
        }

        const int i_max = (k + kl < n) ? (k + kl) : (n - 1);
        const int j_max = (k + ku < n) ? (k + ku) : (n - 1);
        for (int i = k + 1; i <= i_max; ++i) {
            const int lik_at = band_at(ldab, ku, i, k);
            fact[lik_at] /= akk;
            const vm_float_t lik = fact[lik_at];
            for (int j = k + 1; j <= j_max; ++j) {
                fact[band_at(ldab, ku, i, j)] -= lik * fact[band_at(ldab, ku, k, j)];
            }
        }
    }

    for (int k = 0; k < n; ++k) {
        const int i_max = (k + kl < n) ? (k + kl) : (n - 1);
        for (int i = k + 1; i <= i_max; ++i) {
            x[i] -= fact[band_at(ldab, ku, i, k)] * x[k];
        }
    }

    for (int k = n - 1; k >= 0; --k) {
        vm_float_t s = x[k];
        const int j_max = (k + ku < n) ? (k + ku) : (n - 1);
        for (int j = k + 1; j <= j_max; ++j) {
            s -= fact[band_at(ldab, ku, k, j)] * x[j];
        }
        x[k] = s / fact[band_at(ldab, ku, k, k)];
    }

    free(fact);
    return true;
}
