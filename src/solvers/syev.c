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
 * @brief Overflow-safe hypot of two scalars.
 *
 * @param a First value.
 * @param b Second value.
 *
 * @return sqrt(a² + b²).
 */
static vm_float_t syev_hypot(const vm_float_t a, const vm_float_t b)
{
    const vm_float_t aa = VECMAT_FABS(a);
    const vm_float_t bb = VECMAT_FABS(b);

    if (aa < bb) {
        if (bb == VM_F(0.0)) {
            return VM_F(0.0);
        }
        const vm_float_t r = aa / bb;
        return bb * VECMAT_SQRT(VM_F(1.0) + r * r);
    }

    if (aa == VM_F(0.0)) {
        return VM_F(0.0);
    }

    const vm_float_t r = bb / aa;
    return aa * VECMAT_SQRT(VM_F(1.0) + r * r);
}

/**
 * @brief Copy the lower triangle into the upper triangle.
 *
 * Callers may fill only the lower triangle, matching `vm_symv`.
 *
 * @param A Square matrix.
 */
static void syev_symmetrize_lower(vm_mat *A)
{
    const int n = A->rows;
    for (int j = 0; j < n; ++j) {
        for (int i = j + 1; i < n; ++i) {
            *mat_at(A, j, i) = *mat_at(A, i, j);
        }
    }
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
static vm_float_t syev_col_norm(const vm_mat *A, const int r0, const int c)
{
    return vm_nrm2(mat_at(A, r0, c), A->rows - r0);
}

/**
 * @brief Apply Householder `H = I - tau v vᵀ` to `Q` from the right.
 *
 * The reflector acts on columns `k+1 .. n-1`. `v[0]` is implicit 1; the
 * tail is stored in `A[k+2:, k]`.
 *
 * @param Q Orthogonal factor, updated in place.
 * @param A Matrix holding the Householder tail in column `k`.
 * @param tau Householder scale.
 * @param k Reflector index.
 */
static void syev_apply_q(vm_mat *Q, const vm_mat *A, const vm_float_t tau, const int k)
{
    if (tau == VM_F(0.0) || !Q) {
        return;
    }

    const int n = A->rows;
    const int m = n - k - 1;
    const vm_float_t *vtail = mat_at(A, k + 2, k);
    const int rest = m - 1;

    for (int i = 0; i < n; ++i) {
        vm_float_t dot = *mat_at(Q, i, k + 1);
        for (int t = 0; t < rest; ++t) {
            dot += *mat_at(Q, i, k + 2 + t) * vtail[t];
        }
        const vm_float_t w = tau * dot;
        *mat_at(Q, i, k + 1) -= w;
        for (int t = 0; t < rest; ++t) {
            *mat_at(Q, i, k + 2 + t) -= w * vtail[t];
        }
    }
}

/**
 * @brief Reduce a symmetric matrix to tridiagonal form.
 *
 * Householder reflectors zero each column below the subdiagonal. The
 * trailing principal submatrix is updated by a symmetric rank-2 step.
 * `work` holds the length-`n` scratch vector. If `Q` is non-NULL it
 * starts as identity and accumulates the reflectors, so `A = Q T Qᵀ`.
 *
 * @param A Symmetric matrix, overwritten with the Householder data.
 * @param d Diagonal of `T`, length `n`.
 * @param e Subdiagonal of `T`, length `n`. `e[n-1]` is set to 0.
 * @param Q Optional orthogonal factor.
 * @param work Scratch, length `n`.
 */
static void syev_tridiag(vm_mat *A, vm_float_t *d, vm_float_t *e, vm_mat *Q, vm_float_t *work)
{
    const int n = A->rows;

    if (Q) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                *mat_at(Q, i, j) = (i == j) ? VM_F(1.0) : VM_F(0.0);
            }
        }
    }

    for (int k = 0; k < n - 2; ++k) {
        const int m = n - k - 1;
        vm_float_t *x = mat_at(A, k + 1, k);
        const vm_float_t nrm = syev_col_norm(A, k + 1, k);
        if (nrm == VM_F(0.0)) {
            e[k] = VM_F(0.0);
            continue;
        }

        const vm_float_t x0 = x[0];
        const vm_float_t beta = -VECMAT_COPYSIGN(nrm, x0);
        const vm_float_t tau = (beta - x0) / beta;
        const vm_float_t scale = VM_F(1.0) / (x0 - beta);
        for (int r = 1; r < m; ++r) {
            x[r] *= scale;
        }
        x[0] = beta;
        e[k] = beta;

        /* p = A2 v, with v[0] = 1 and v[1:] stored in x[1:]. */
        vm_float_t *col0 = mat_at(A, k + 1, k + 1);
        for (int i = 0; i < m; ++i) {
            work[i] = col0[i];
        }
        for (int j = 1; j < m; ++j) {
            vm_axpy(work, x[j], mat_at(A, k + 1, k + 1 + j), m);
        }

        vm_float_t vdotp = work[0];
        if (m > 1) {
            vdotp += vm_dot(x + 1, work + 1, m - 1);
        }
        const vm_float_t kappa = VM_F(0.5) * tau * vdotp;

        /* w = tau p - tau kappa v, written back over p. */
        for (int i = 0; i < m; ++i) {
            work[i] *= tau;
        }
        work[0] -= tau * kappa;
        if (m > 1) {
            vm_axpy(work + 1, -tau * kappa, x + 1, m - 1);
        }

        /* A2 := A2 - v wᵀ - w vᵀ. */
        for (int c = 0; c < m; ++c) {
            vm_float_t *col = mat_at(A, k + 1, k + 1 + c);
            const vm_float_t vc = (c == 0) ? VM_F(1.0) : x[c];
            const vm_float_t wc = work[c];
            col[0] -= wc + work[0] * vc;
            if (m > 1) {
                vm_axpy(col + 1, -wc, x + 1, m - 1);
                vm_axpy(col + 1, -vc, work + 1, m - 1);
            }
        }

        syev_apply_q(Q, A, tau, k);
    }

    for (int i = 0; i < n; ++i) {
        d[i] = *mat_at(A, i, i);
    }
    if (n >= 2) {
        e[n - 2] = *mat_at(A, n - 1, n - 2);
    }
    e[n - 1] = VM_F(0.0);
}

/**
 * @brief Implicit QL on a symmetric tridiagonal.
 *
 * Wilkinson shift. `d` holds the diagonal on entry and the eigenvalues
 * on success. If `Z` is non-NULL, Givens rotations accumulate into its
 * columns. Returns false when an eigenvalue does not converge.
 *
 * @param d Diagonal / eigenvalues, length `n`.
 * @param e Subdiagonal, length `n`. Overwritten.
 * @param n Order.
 * @param Z Optional eigenvector matrix of the tridiagonal.
 *
 * @return True on convergence.
 */
static bool syev_ql(vm_float_t *d, vm_float_t *e, const int n, vm_mat *Z)
{
    if (n <= 1) {
        return true;
    }

    e[n - 1] = VM_F(0.0);
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                const vm_float_t dd = VECMAT_FABS(d[m]) + VECMAT_FABS(d[m + 1]);
                if (VECMAT_FABS(e[m]) <= VECMAT_EPSILON * dd) {
                    break;
                }
            }
            if (m != l) {
                if (iter++ == 60) {
                    return false;
                }

                vm_float_t g = (d[l + 1] - d[l]) / (VM_F(2.0) * e[l]);
                vm_float_t r = syev_hypot(g, VM_F(1.0));
                g = d[m] - d[l] + e[l] / (g + VECMAT_COPYSIGN(r, g));
                vm_float_t s = VM_F(1.0);
                vm_float_t c = VM_F(1.0);
                vm_float_t p = VM_F(0.0);
                int i;
                for (i = m - 1; i >= l; --i) {
                    vm_float_t f = s * e[i];
                    const vm_float_t b = c * e[i];
                    r = syev_hypot(f, g);
                    e[i + 1] = r;
                    if (r == VM_F(0.0)) {
                        d[i + 1] -= p;
                        e[m] = VM_F(0.0);
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + VM_F(2.0) * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    if (Z) {
                        for (int row = 0; row < n; ++row) {
                            f = *mat_at(Z, row, i + 1);
                            *mat_at(Z, row, i + 1) = s * *mat_at(Z, row, i) + c * f;
                            *mat_at(Z, row, i) = c * *mat_at(Z, row, i) - s * f;
                        }
                    }
                }
                if (r == VM_F(0.0) && i >= l) {
                    continue;
                }
                d[l] -= p;
                e[l] = g;
                e[m] = VM_F(0.0);
            }
        } while (m != l);
    }

    return true;
}

/**
 * @brief Sort eigenvalues descending and permute eigenvector columns.
 *
 * @param eigenvalues Eigenvalues, length `n`.
 * @param V Optional eigenvector matrix.
 * @param n Order.
 */
static void syev_sort_desc(vm_float_t *eigenvalues, vm_mat *V, const int n)
{
    for (int i = 0; i < n - 1; ++i) {
        int max_j = i;
        for (int j = i + 1; j < n; ++j) {
            if (eigenvalues[j] > eigenvalues[max_j]) {
                max_j = j;
            }
        }
        if (max_j == i) {
            continue;
        }
        const vm_float_t tmp = eigenvalues[i];
        eigenvalues[i] = eigenvalues[max_j];
        eigenvalues[max_j] = tmp;
        if (V) {
            vm_float_t *ci = mat_at(V, 0, i);
            vm_float_t *cj = mat_at(V, 0, max_j);
            for (int r = 0; r < n; ++r) {
                const vm_float_t t = ci[r];
                ci[r] = cj[r];
                cj[r] = t;
            }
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

    syev_symmetrize_lower(A);

    if (n == 1) {
        eigenvalues[0] = *mat_at(A, 0, 0);
        if (V) {
            *mat_at(V, 0, 0) = VM_F(1.0);
        }
        return true;
    }

    vm_float_t *e = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *work = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    if (!e || !work) {
        free(e);
        free(work);
        return false;
    }

    syev_tridiag(A, eigenvalues, e, V, work);
    const bool ok = syev_ql(eigenvalues, e, n, V);
    free(e);
    free(work);
    if (!ok) {
        return false;
    }

    syev_sort_desc(eigenvalues, V, n);
    return true;
}
