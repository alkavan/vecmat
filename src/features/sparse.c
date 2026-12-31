// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vecmat.h>

/**
 * @brief Sparse matrix triplet (row, column, value).
 */
typedef struct {
    int r;         /**< Row index */
    int c;         /**< Column index */
    vm_float_t v;  /**< Entry value */
} vm_trip;

void vm_spmat_init(vm_spmat *A)
{
    if (!A) {
        return;
    }
    A->n = 0;
    A->nnz = 0;
    A->row_ptr = NULL;
    A->col = NULL;
    A->val = NULL;
}

void vm_spmat_free(vm_spmat *A)
{
    if (!A) {
        return;
    }
    free(A->row_ptr);
    free(A->col);
    free(A->val);
    vm_spmat_init(A);
}

/**
 * @brief Compare triplets by (row, col) for qsort.
 *
 * @param pa First triplet.
 * @param pb Second triplet.
 *
 * @return -1, 0, or 1.
 */
static int trip_cmp(const void *pa, const void *pb)
{
    const vm_trip *a = (const vm_trip *)pa;
    const vm_trip *b = (const vm_trip *)pb;
    if (a->r != b->r) {
        return (a->r < b->r) ? -1 : 1;
    }
    if (a->c != b->c) {
        return (a->c < b->c) ? -1 : 1;
    }
    return 0;
}

/**
 * @brief Dot product of two vectors.
 *
 * @param a First vector.
 * @param b Second vector.
 * @param n Length.
 *
 * @return a·b.
 */
static vm_float_t vec_dot(const vm_float_t *a, const vm_float_t *b, const int n)
{
    vm_float_t s = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

/**
 * @brief Euclidean (L2) norm of a vector.
 *
 * @param a Vector.
 * @param n Length.
 *
 * @return ||a||₂.
 */
static vm_float_t vec_norm2(const vm_float_t *a, const int n)
{
    return VECMAT_SQRT(vec_dot(a, a, n));
}

/**
 * @brief Copy a vector.
 *
 * @param dst Destination.
 * @param src Source.
 * @param n Length.
 */
static void vec_copy(vm_float_t *dst, const vm_float_t *src, const int n)
{
    memcpy(dst, src, (size_t)n * sizeof(vm_float_t));
}

/**
 * @brief Set a vector to zero.
 *
 * @param y Vector.
 * @param n Length.
 */
static void vec_zero(vm_float_t *y, const int n)
{
    memset(y, 0, (size_t)n * sizeof(vm_float_t));
}

bool vm_spmat_from_triplets(vm_spmat *A, const int n, const int nnz,
                            const int *row, const int *col, const vm_float_t *val)
{
    if (!A || n <= 0 || nnz < 0 || (nnz > 0 && (!row || !col || !val))) {
        return false;
    }

    vm_trip *t = NULL;
    if (nnz > 0) {
        t = (vm_trip *)malloc((size_t)nnz * sizeof(vm_trip));
        if (!t) {
            return false;
        }
    }

    int kept = 0;
    for (int k = 0; k < nnz; ++k) {
        if (row[k] < 0 || row[k] >= n || col[k] < 0 || col[k] >= n) {
            continue;
        }
        t[kept].r = row[k];
        t[kept].c = col[k];
        t[kept].v = val[k];
        ++kept;
    }

    if (kept > 1) {
        qsort(t, (size_t)kept, sizeof(vm_trip), trip_cmp);
    }

    int uniq = 0;
    for (int k = 0; k < kept; ++k) {
        if (uniq > 0 && t[k].r == t[uniq - 1].r && t[k].c == t[uniq - 1].c) {
            t[uniq - 1].v += t[k].v;
        } else {
            t[uniq++] = t[k];
        }
    }

    int *row_ptr = calloc((size_t)n + 1u, sizeof(int));
    int *cidx = NULL;
    vm_float_t *aval = NULL;

    if (uniq > 0) {
        cidx = (int *)malloc((size_t)uniq * sizeof(int));
        aval = malloc((size_t)uniq * sizeof(vm_float_t));
    }

    if (!row_ptr || (uniq > 0 && (!cidx || !aval))) {
        free(t);
        free(row_ptr);
        free(cidx);
        free(aval);
        return false;
    }

    for (int k = 0; k < uniq; ++k) {
        cidx[k] = t[k].c;
        aval[k] = t[k].v;
        row_ptr[t[k].r + 1] += 1;
    }
    for (int i = 0; i < n; ++i) {
        row_ptr[i + 1] += row_ptr[i];
    }

    free(t);
    vm_spmat_free(A);
    A->n = n;
    A->nnz = uniq;
    A->row_ptr = row_ptr;
    A->col = cidx;
    A->val = aval;
    return true;
}

void vm_spmv(vm_float_t *y, const vm_spmat *A, const vm_float_t *x)
{
    if (!y || !A || !A->row_ptr || !x || A->n <= 0) {
        return;
    }
    const int n = A->n;
    for (int i = 0; i < n; ++i) {
        vm_float_t s = VM_F(0.0);
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            s += A->val[k] * x[A->col[k]];
        }
        y[i] = s;
    }
}

bool vm_spmat_diag(const vm_spmat *A, vm_float_t *d)
{
    if (!A || !A->row_ptr || !d || A->n <= 0) {
        return false;
    }
    const int n = A->n;
    vec_zero(d, n);
    for (int i = 0; i < n; ++i) {
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            if (A->col[k] == i) {
                d[i] = A->val[k];
                break;
            }
        }
    }
    return true;
}

void vm_cscmat_init(vm_cscmat *A)
{
    if (!A) {
        return;
    }
    A->n = 0;
    A->nnz = 0;
    A->col_ptr = NULL;
    A->row = NULL;
    A->val = NULL;
}

void vm_cscmat_free(vm_cscmat *A)
{
    if (!A) {
        return;
    }
    free(A->col_ptr);
    free(A->row);
    free(A->val);
    vm_cscmat_init(A);
}

/**
 * @brief Compare triplets by (col, row) for qsort.
 *
 * @param pa First triplet.
 * @param pb Second triplet.
 *
 * @return -1, 0, or 1.
 */
static int trip_cmp_csc(const void *pa, const void *pb)
{
    const vm_trip *a = (const vm_trip *)pa;
    const vm_trip *b = (const vm_trip *)pb;
    if (a->c != b->c) {
        return (a->c < b->c) ? -1 : 1;
    }
    if (a->r != b->r) {
        return (a->r < b->r) ? -1 : 1;
    }
    return 0;
}

bool vm_cscmat_from_triplets(vm_cscmat *A, const int n, const int nnz,
                             const int *row, const int *col, const vm_float_t *val)
{
    if (!A || n <= 0 || nnz < 0 || (nnz > 0 && (!row || !col || !val))) {
        return false;
    }

    vm_trip *t = NULL;
    if (nnz > 0) {
        t = (vm_trip *)malloc((size_t)nnz * sizeof(vm_trip));
        if (!t) {
            return false;
        }
    }

    int kept = 0;
    for (int k = 0; k < nnz; ++k) {
        if (row[k] < 0 || row[k] >= n || col[k] < 0 || col[k] >= n) {
            continue;
        }
        t[kept].r = row[k];
        t[kept].c = col[k];
        t[kept].v = val[k];
        ++kept;
    }

    if (kept > 1) {
        qsort(t, (size_t)kept, sizeof(vm_trip), trip_cmp_csc);
    }

    int uniq = 0;
    for (int k = 0; k < kept; ++k) {
        if (uniq > 0 && t[k].r == t[uniq - 1].r && t[k].c == t[uniq - 1].c) {
            t[uniq - 1].v += t[k].v;
        } else {
            t[uniq++] = t[k];
        }
    }

    int *col_ptr = calloc((size_t)n + 1u, sizeof(int));
    int *ridx = NULL;
    vm_float_t *aval = NULL;

    if (uniq > 0) {
        ridx = (int *)malloc((size_t)uniq * sizeof(int));
        aval = malloc((size_t)uniq * sizeof(vm_float_t));
    }

    if (!col_ptr || (uniq > 0 && (!ridx || !aval))) {
        free(t);
        free(col_ptr);
        free(ridx);
        free(aval);
        return false;
    }

    for (int k = 0; k < uniq; ++k) {
        ridx[k] = t[k].r;
        aval[k] = t[k].v;
        col_ptr[t[k].c + 1] += 1;
    }
    for (int j = 0; j < n; ++j) {
        col_ptr[j + 1] += col_ptr[j];
    }

    free(t);
    vm_cscmat_free(A);
    A->n = n;
    A->nnz = uniq;
    A->col_ptr = col_ptr;
    A->row = ridx;
    A->val = aval;
    return true;
}

bool vm_cscmat_from_csr(vm_cscmat *C, const vm_spmat *A)
{
    if (!C || !A || !A->row_ptr || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    const int nnz = A->nnz;
    int *col_ptr = calloc((size_t)n + 1u, sizeof(int));
    int *row = NULL;
    vm_float_t *val = NULL;
    int *next = NULL;

    if (nnz > 0) {
        row = (int *)malloc((size_t)nnz * sizeof(int));
        val = (vm_float_t *)malloc((size_t)nnz * sizeof(vm_float_t));
        next = (int *)malloc((size_t)n * sizeof(int));
    }

    if (!col_ptr || (nnz > 0 && (!row || !val || !next))) {
        free(col_ptr);
        free(row);
        free(val);
        free(next);
        return false;
    }

    for (int i = 0; i < n; ++i) {
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            const int j = A->col[k];
            if (j < 0 || j >= n) {
                free(col_ptr);
                free(row);
                free(val);
                free(next);
                return false;
            }
            col_ptr[j + 1] += 1;
        }
    }
    for (int j = 0; j < n; ++j) {
        col_ptr[j + 1] += col_ptr[j];
    }

    if (nnz > 0) {
        memcpy(next, col_ptr, (size_t)n * sizeof(int));
        for (int i = 0; i < n; ++i) {
            const int end = A->row_ptr[i + 1];
            for (int k = A->row_ptr[i]; k < end; ++k) {
                const int j = A->col[k];
                const int dst = next[j]++;
                row[dst] = i;
                val[dst] = A->val[k];
            }
        }
    }

    free(next);
    vm_cscmat_free(C);
    C->n = n;
    C->nnz = nnz;
    C->col_ptr = col_ptr;
    C->row = row;
    C->val = val;
    return true;
}

void vm_cscmv(vm_float_t *y, const vm_cscmat *A, const vm_float_t *x)
{
    if (!y || !A || !A->col_ptr || !x || A->n <= 0) {
        return;
    }
    const int n = A->n;
    vec_zero(y, n);
    for (int j = 0; j < n; ++j) {
        const vm_float_t xj = x[j];
        const int end = A->col_ptr[j + 1];
        for (int k = A->col_ptr[j]; k < end; ++k) {
            y[A->row[k]] += A->val[k] * xj;
        }
    }
}

/**
 * @brief Apply Jacobi preconditioner: z_i = r_i / d_i.
 *
 * @param z Output vector.
 * @param d Diagonal.
 * @param r Residual.
 * @param n Length.
 */
static void jacobi_apply(vm_float_t *z, const vm_float_t *d, const vm_float_t *r, const int n)
{
    for (int i = 0; i < n; ++i) {
        const vm_float_t di = d[i];
        z[i] = (VECMAT_FABS(di) > VECMAT_EPSILON) ? (r[i] / di) : r[i];
    }
}

/**
 * @brief Apply symmetric Gauss–Seidel (SSOR, ω = 1): (D+L) D⁻¹ (D+U) z = r.
 *
 * @param z Output vector.
 * @param A CSR matrix.
 * @param d Diagonal of A.
 * @param r Residual.
 * @param tmp Workspace (length n).
 */
static void ssor_apply(vm_float_t *z, const vm_spmat *A, const vm_float_t *d,
                          const vm_float_t *r, vm_float_t *tmp)
{
    const int n = A->n;
    for (int i = 0; i < n; ++i) {
        vm_float_t s = r[i];
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            const int j = A->col[k];
            if (j < i) {
                s -= A->val[k] * tmp[j];
            }
        }
        const vm_float_t di = d[i];
        tmp[i] = (VECMAT_FABS(di) > VECMAT_EPSILON) ? (s / di) : s;
    }
    for (int i = n - 1; i >= 0; --i) {
        const vm_float_t di = d[i];
        vm_float_t s = (VECMAT_FABS(di) > VECMAT_EPSILON) ? (di * tmp[i]) : tmp[i];
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            const int j = A->col[k];
            if (j > i) {
                s -= A->val[k] * z[j];
            }
        }
        z[i] = (VECMAT_FABS(di) > VECMAT_EPSILON) ? (s / di) : s;
    }
}

/**
 * @brief Incomplete Cholesky IC(0) factor for preconditioning.
 */
typedef struct {
    vm_spmat L;  /**< Lower factor L in CSR (A ≈ L Lᵀ) */
    int *diag;   /**< Index of diagonal entry in each row of L */
    bool ok;     /**< true if factorization succeeded */
} vm_ic0;

/**
 * @brief Free IC(0) factor data.
 * @param ic IC(0) handle (can be NULL).
 */
static void ic0_free(vm_ic0 *ic)
{
    if (!ic) {
        return;
    }
    vm_spmat_free(&ic->L);
    free(ic->diag);
    ic->diag = NULL;
    ic->ok = false;
}

/**
 * @brief Build incomplete Cholesky IC(0) factor of A (lower triangle).
 *
 * @param ic Output IC(0) handle.
 * @param A SPD-like CSR matrix with a full diagonal.
 *
 * @return true on success, false on breakdown or error.
 */
static bool ic0_factor(vm_ic0 *ic, const vm_spmat *A)
{
    vm_spmat_init(&ic->L);
    ic->diag = NULL;
    ic->ok = false;
    if (!A || !A->row_ptr || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    int lower = 0;
    for (int i = 0; i < n; ++i) {
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            if (A->col[k] <= i) {
                ++lower;
            }
        }
    }

    int *row_ptr = calloc((size_t)n + 1u, sizeof(int));
    int *col = malloc((size_t)lower * sizeof(int));
    vm_float_t *val = malloc((size_t)lower * sizeof(vm_float_t));
    int *diag = malloc((size_t)n * sizeof(int));
    if (!row_ptr || (lower > 0 && (!col || !val)) || !diag) {
        free(row_ptr);
        free(col);
        free(val);
        free(diag);
        return false;
    }

    int w = 0;
    for (int i = 0; i < n; ++i) {
        row_ptr[i] = w;
        diag[i] = -1;
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            if (A->col[k] <= i) {
                col[w] = A->col[k];
                val[w] = A->val[k];
                if (A->col[k] == i) {
                    diag[i] = w;
                }
                ++w;
            }
        }
        if (diag[i] < 0) {
            free(row_ptr);
            free(col);
            free(val);
            free(diag);
            return false;
        }
    }
    row_ptr[n] = w;

    ic->L.n = n;
    ic->L.nnz = w;
    ic->L.row_ptr = row_ptr;
    ic->L.col = col;
    ic->L.val = val;
    ic->diag = diag;

    for (int i = 0; i < n; ++i) {
        const int i_end = row_ptr[i + 1];
        for (int p = row_ptr[i]; p < i_end; ++p) {
            const int j = col[p];
            vm_float_t s = val[p];
            int pi = row_ptr[i];
            int pj = row_ptr[j];
            const int i_lim = p;
            const int j_lim = diag[j];
            while (pi < i_lim && pj < j_lim) {
                const int ci = col[pi];
                const int cj = col[pj];
                if (ci == cj) {
                    s -= val[pi] * val[pj];
                    ++pi;
                    ++pj;
                } else if (ci < cj) {
                    ++pi;
                } else {
                    ++pj;
                }
            }
            if (j < i) {
                const vm_float_t ljj = val[diag[j]];
                if (VECMAT_FABS(ljj) <= VECMAT_EPSILON) {
                    ic0_free(ic);
                    return false;
                }
                val[p] = s / ljj;
            } else {
                if (s <= VECMAT_EPSILON) {
                    ic0_free(ic);
                    return false;
                }
                val[p] = VECMAT_SQRT(s);
            }
        }
    }

    ic->ok = true;
    return true;
}

/**
 * @brief Apply IC(0): solve L Lᵀ z = r.
 *
 * @param z Output vector.
 * @param ic IC(0) factor.
 * @param r Residual.
 * @param tmp Workspace (length n).
 */
static void ic0_apply(vm_float_t *z, const vm_ic0 *ic, const vm_float_t *r, vm_float_t *tmp)
{
    const vm_spmat *L = &ic->L;
    const int n = L->n;

    for (int i = 0; i < n; ++i) {
        vm_float_t s = r[i];
        const int end = L->row_ptr[i + 1];
        for (int k = L->row_ptr[i]; k < end; ++k) {
            const int j = L->col[k];
            if (j < i) {
                s -= L->val[k] * tmp[j];
            }
        }
        tmp[i] = s / L->val[ic->diag[i]];
    }

    /* Lᵀ z = tmp, scatter off-diagonals of each row of L. */
    vec_copy(z, tmp, n);
    for (int i = n - 1; i >= 0; --i) {
        z[i] /= L->val[ic->diag[i]];
        const int end = L->row_ptr[i + 1];
        for (int k = L->row_ptr[i]; k < end; ++k) {
            const int j = L->col[k];
            if (j < i) {
                z[j] -= L->val[k] * z[i];
            }
        }
    }
}

/**
 * @brief Incomplete LU ILU(0) factor for preconditioning.
 */
typedef struct {
    vm_spmat LU; /**< Combined L\\U factor in CSR (A ≈ L U) */
    int *diag;   /**< Index of diagonal entry in each row of LU */
    bool ok;     /**< true if factorization succeeded */
} vm_ilu0;

/**
 * @brief Free ILU(0) factor data.
 * @param ilu ILU(0) handle (can be NULL).
 */
static void ilu0_free(vm_ilu0 *ilu)
{
    if (!ilu) {
        return;
    }
    vm_spmat_free(&ilu->LU);
    free(ilu->diag);
    ilu->diag = NULL;
    ilu->ok = false;
}

/**
 * @brief Find column `col` in CSR row `row`. Columns in a row are sorted.
 *
 * @param A CSR matrix.
 * @param row Row index.
 * @param col Column index.
 *
 * @return Index into `A->col` / `A->val`, or -1 when missing.
 */
static int csr_find(const vm_spmat *A, const int row, const int col)
{
    int lo = A->row_ptr[row];
    int hi = A->row_ptr[row + 1];
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (A->col[mid] == col) {
            return mid;
        }
        if (A->col[mid] < col) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return -1;
}

/**
 * @brief Build incomplete LU ILU(0) factor of A.
 *
 * @param ilu Output ILU(0) handle.
 * @param A CSR matrix with a full diagonal and sorted columns.
 *
 * @return true on success, false on breakdown or error.
 */
static bool ilu0_factor(vm_ilu0 *ilu, const vm_spmat *A)
{
    vm_spmat_init(&ilu->LU);
    ilu->diag = NULL;
    ilu->ok = false;
    if (!A || !A->row_ptr || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    const int nnz = A->nnz;
    int *row_ptr = (int *)malloc(((size_t)n + 1u) * sizeof(int));
    int *col = NULL;
    vm_float_t *val = NULL;
    int *diag = (int *)malloc((size_t)n * sizeof(int));

    if (nnz > 0) {
        col = (int *)malloc((size_t)nnz * sizeof(int));
        val = (vm_float_t *)malloc((size_t)nnz * sizeof(vm_float_t));
    }

    if (!row_ptr || !diag || (nnz > 0 && (!col || !val))) {
        free(row_ptr);
        free(col);
        free(val);
        free(diag);
        return false;
    }

    memcpy(row_ptr, A->row_ptr, ((size_t)n + 1u) * sizeof(int));
    if (nnz > 0) {
        memcpy(col, A->col, (size_t)nnz * sizeof(int));
        memcpy(val, A->val, (size_t)nnz * sizeof(vm_float_t));
    }

    for (int i = 0; i < n; ++i) {
        diag[i] = -1;
        const int end = row_ptr[i + 1];
        for (int k = row_ptr[i]; k < end; ++k) {
            if (col[k] == i) {
                diag[i] = k;
                break;
            }
        }

        if (diag[i] < 0) {
            free(row_ptr);
            free(col);
            free(val);
            free(diag);
            return false;
        }
    }

    ilu->LU.n = n;
    ilu->LU.nnz = nnz;
    ilu->LU.row_ptr = row_ptr;
    ilu->LU.col = col;
    ilu->LU.val = val;
    ilu->diag = diag;

    for (int i = 0; i < n; ++i) {
        const int i_end = row_ptr[i + 1];
        for (int p = row_ptr[i]; p < i_end; ++p) {
            const int k = col[p];
            if (k >= i) {
                break;
            }

            const vm_float_t ukk = val[diag[k]];
            if (VECMAT_FABS(ukk) <= VECMAT_EPSILON) {
                ilu0_free(ilu);
                return false;
            }

            val[p] /= ukk;
            const vm_float_t lik = val[p];
            const int k_end = row_ptr[k + 1];
            for (int q = diag[k] + 1; q < k_end; ++q) {
                const int j = col[q];
                const int found = csr_find(&ilu->LU, i, j);
                if (found >= 0) {
                    val[found] -= lik * val[q];
                }
            }
        }
        if (VECMAT_FABS(val[diag[i]]) <= VECMAT_EPSILON) {
            ilu0_free(ilu);
            return false;
        }
    }

    ilu->ok = true;
    return true;
}

/**
 * @brief Apply ILU(0): solve L U z = r.
 *
 * @param z Output vector.
 * @param ilu ILU(0) factor.
 * @param r Residual.
 * @param tmp Workspace (length n).
 */
static void ilu0_apply(vm_float_t *z, const vm_ilu0 *ilu, const vm_float_t *r, vm_float_t *tmp)
{
    const vm_spmat *LU = &ilu->LU;
    const int n = LU->n;

    for (int i = 0; i < n; ++i) {
        vm_float_t s = r[i];
        const int end = LU->row_ptr[i + 1];
        for (int k = LU->row_ptr[i]; k < end; ++k) {
            const int j = LU->col[k];
            if (j < i) {
                s -= LU->val[k] * tmp[j];
            }
        }
        tmp[i] = s;
    }

    for (int i = n - 1; i >= 0; --i) {
        vm_float_t s = tmp[i];
        const int end = LU->row_ptr[i + 1];
        for (int k = LU->row_ptr[i]; k < end; ++k) {
            const int j = LU->col[k];
            if (j > i) {
                s -= LU->val[k] * z[j];
            }
        }
        z[i] = s / LU->val[ilu->diag[i]];
    }
}

enum {
    VM_AMG_DENSE_MAX = 64
};

/**
 * @brief Two-level aggregation AMG used as a KSP preconditioner.
 */
typedef struct {
    int n;                 /**< Fine order */
    int nc;                /**< Coarse order */
    const vm_spmat *A;     /**< Fine matrix (not owned) */
    int *agg;              /**< Aggregate id of each fine unknown */
    vm_spmat Ac;           /**< Galerkin coarse operator */
    vm_float_t *diag;      /**< Fine diagonal */
    vm_float_t *rf;        /**< Fine residual workspace */
    vm_float_t *ax;        /**< Fine matvec workspace */
    vm_float_t *rc;        /**< Coarse residual */
    vm_float_t *ec;        /**< Coarse correction */
    vm_float_t *ctmp;      /**< Coarse workspace */
    vm_mat coarse_lu;      /**< Dense coarse factor when `nc` is small */
    int *coarse_pivot;     /**< Pivot of `coarse_lu` */
    vm_ilu0 coarse_ilu;    /**< ILU(0) coarse factor when `nc` is large */
    bool dense_ok;         /**< true when the dense coarse factor is valid */
    bool ok;               /**< true if setup succeeded */
} vm_amg;

/**
 * @brief Free AMG data.
 * @param amg AMG handle (can be NULL).
 */
static void amg_free(vm_amg *amg)
{
    if (!amg) {
        return;
    }
    free(amg->agg);
    free(amg->diag);
    free(amg->rf);
    free(amg->ax);
    free(amg->rc);
    free(amg->ec);
    free(amg->ctmp);
    free(amg->coarse_pivot);
    vm_spmat_free(&amg->Ac);
    vm_mat_free(&amg->coarse_lu);
    ilu0_free(&amg->coarse_ilu);
    amg->A = NULL;
    amg->agg = NULL;
    amg->diag = NULL;
    amg->rf = NULL;
    amg->ax = NULL;
    amg->rc = NULL;
    amg->ec = NULL;
    amg->ctmp = NULL;
    amg->coarse_pivot = NULL;
    amg->n = 0;
    amg->nc = 0;
    amg->dense_ok = false;
    amg->ok = false;
}

/**
 * @brief Weighted Jacobi sweep: x += ω D⁻¹ (r − A x).
 *
 * @param x Current iterate, updated in place.
 * @param A Fine CSR matrix.
 * @param d Diagonal of A.
 * @param r Right-hand side of the correction equation.
 * @param ax Workspace for A x.
 * @param n Length.
 * @param omega Relaxation weight.
 */
static void amg_jacobi_smooth(vm_float_t *x, const vm_spmat *A, const vm_float_t *d,
                              const vm_float_t *r, vm_float_t *ax, const int n,
                              const vm_float_t omega)
{
    vm_spmv(ax, A, x);
    for (int i = 0; i < n; ++i) {
        const vm_float_t di = d[i];
        if (VECMAT_FABS(di) > VECMAT_EPSILON) {
            x[i] += omega * (r[i] - ax[i]) / di;
        }
    }
}

/**
 * @brief Build a two-level aggregation hierarchy of A.
 *
 * Strength uses `|a_ij| >= (1/4) max_{k≠i} |a_ik|`. Prolongation is
 * piecewise constant. The coarse operator is Galerkin `Pᵀ A P`.
 *
 * @param amg Output AMG handle.
 * @param A CSR matrix with a usable diagonal.
 *
 * @return true on success, false on breakdown or error.
 */
static bool amg_setup(vm_amg *amg, const vm_spmat *A)
{
    memset(amg, 0, sizeof(*amg));
    vm_spmat_init(&amg->Ac);
    vm_spmat_init(&amg->coarse_ilu.LU);
    amg->coarse_lu.rows = 0;
    amg->coarse_lu.cols = 0;
    amg->coarse_lu.data = NULL;

    if (!A || !A->row_ptr || A->n <= 1) {
        return false;
    }

    const int n = A->n;
    amg->n = n;
    amg->A = A;
    amg->agg = (int *)malloc((size_t)n * sizeof(int));
    amg->diag = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    amg->rf = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    amg->ax = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    if (!amg->agg || !amg->diag || !amg->rf || !amg->ax || !vm_spmat_diag(A, amg->diag)) {
        amg_free(amg);
        return false;
    }

    for (int i = 0; i < n; ++i) {
        amg->agg[i] = -1;
        if (VECMAT_FABS(amg->diag[i]) <= VECMAT_EPSILON) {
            amg_free(amg);
            return false;
        }
    }

    int nc = 0;
    for (int i = 0; i < n; ++i) {
        if (amg->agg[i] >= 0) {
            continue;
        }

        vm_float_t max_off = VM_F(0.0);
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            if (A->col[k] != i) {
                const vm_float_t a = VECMAT_FABS(A->val[k]);
                if (a > max_off) {
                    max_off = a;
                }
            }
        }

        amg->agg[i] = nc;
        const vm_float_t thresh = VM_F(0.25) * max_off;
        for (int k = A->row_ptr[i]; k < end; ++k) {
            const int j = A->col[k];
            if (j == i || amg->agg[j] >= 0) {
                continue;
            }
            if (VECMAT_FABS(A->val[k]) >= thresh) {
                amg->agg[j] = nc;
            }
        }
        ++nc;
    }

    if (nc <= 0 || nc >= n) {
        amg_free(amg);
        return false;
    }

    amg->nc = nc;
    amg->rc = (vm_float_t *)malloc((size_t)nc * sizeof(vm_float_t));
    amg->ec = (vm_float_t *)malloc((size_t)nc * sizeof(vm_float_t));
    amg->ctmp = (vm_float_t *)malloc((size_t)nc * sizeof(vm_float_t));
    if (!amg->rc || !amg->ec || !amg->ctmp) {
        amg_free(amg);
        return false;
    }

    int *c_row = NULL;
    int *c_col = NULL;
    vm_float_t *c_val = NULL;
    if (A->nnz > 0) {
        c_row = (int *)malloc((size_t)A->nnz * sizeof(int));
        c_col = (int *)malloc((size_t)A->nnz * sizeof(int));
        c_val = (vm_float_t *)malloc((size_t)A->nnz * sizeof(vm_float_t));
        if (!c_row || !c_col || !c_val) {
            free(c_row);
            free(c_col);
            free(c_val);
            amg_free(amg);
            return false;
        }
    }

    int ct = 0;
    for (int i = 0; i < n; ++i) {
        const int end = A->row_ptr[i + 1];
        for (int k = A->row_ptr[i]; k < end; ++k) {
            c_row[ct] = amg->agg[i];
            c_col[ct] = amg->agg[A->col[k]];
            c_val[ct] = A->val[k];
            ++ct;
        }
    }

    const bool coarse_ok = vm_spmat_from_triplets(&amg->Ac, nc, ct, c_row, c_col, c_val);
    free(c_row);
    free(c_col);
    free(c_val);
    if (!coarse_ok) {
        amg_free(amg);
        return false;
    }

    if (nc <= VM_AMG_DENSE_MAX) {
        amg->coarse_lu = vm_mat_alloc(nc, nc);
        amg->coarse_pivot = (int *)malloc((size_t)nc * sizeof(int));
        if (!amg->coarse_lu.data || !amg->coarse_pivot) {
            amg_free(amg);
            return false;
        }
        for (int i = 0; i < nc; ++i) {
            const int end = amg->Ac.row_ptr[i + 1];
            for (int k = amg->Ac.row_ptr[i]; k < end; ++k) {
                vm_mat_set(&amg->coarse_lu, i, amg->Ac.col[k], amg->Ac.val[k]);
            }
        }
        if (vm_lu_factor(&amg->coarse_lu, amg->coarse_pivot, NULL)) {
            amg->dense_ok = true;
        }
    }

    if (!amg->dense_ok && !ilu0_factor(&amg->coarse_ilu, &amg->Ac)) {
        /* Coarse Jacobi still applies when both factors fail. */
        amg->dense_ok = false;
    }

    amg->ok = true;
    return true;
}

/**
 * @brief Solve the coarse correction `Ac e = r`.
 *
 * @param amg AMG handle.
 * @param e Coarse correction.
 * @param r Coarse residual.
 */
static void amg_coarse_solve(const vm_amg *amg, vm_float_t *e, const vm_float_t *r)
{
    const int nc = amg->nc;
    if (amg->dense_ok && vm_lu_solve(&amg->coarse_lu, amg->coarse_pivot, r, e)) {
        return;
    }
    if (amg->coarse_ilu.ok) {
        ilu0_apply(e, &amg->coarse_ilu, r, amg->ctmp);
        return;
    }

    if (!vm_spmat_diag(&amg->Ac, amg->ctmp)) {
        vec_copy(e, r, nc);
        return;
    }
    jacobi_apply(e, amg->ctmp, r, nc);
}

/**
 * @brief Apply one AMG V-cycle: z ≈ M⁻¹ r, starting from z = 0.
 *
 * @param z Output vector.
 * @param amg AMG handle.
 * @param r Residual.
 */
static void amg_apply(vm_float_t *z, const vm_amg *amg, const vm_float_t *r)
{
    const int n = amg->n;
    const int nc = amg->nc;
    const vm_float_t omega = VM_F(2.0) / VM_F(3.0);

    vec_zero(z, n);
    amg_jacobi_smooth(z, amg->A, amg->diag, r, amg->ax, n, omega);
    amg_jacobi_smooth(z, amg->A, amg->diag, r, amg->ax, n, omega);

    vm_spmv(amg->ax, amg->A, z);
    for (int i = 0; i < n; ++i) {
        amg->rf[i] = r[i] - amg->ax[i];
    }

    vec_zero(amg->rc, nc);
    for (int i = 0; i < n; ++i) {
        amg->rc[amg->agg[i]] += amg->rf[i];
    }

    amg_coarse_solve(amg, amg->ec, amg->rc);
    for (int i = 0; i < n; ++i) {
        z[i] += amg->ec[amg->agg[i]];
    }

    amg_jacobi_smooth(z, amg->A, amg->diag, r, amg->ax, n, omega);
    amg_jacobi_smooth(z, amg->A, amg->diag, r, amg->ax, n, omega);
}

/**
 * @brief Left preconditioner for iterative solvers (CG / BiCGSTAB / GMRES).
 */
typedef struct {
    vm_ksp_prec_t kind;  /**< NONE, JACOBI, SSOR, IC0, ILU0, or AMG */
    const vm_spmat *A;   /**< matrix being preconditioned (not owned) */
    vm_float_t *diag;    /**< diagonal of A (Jacobi / SSOR / IC0 / ILU0 / AMG fallback) */
    vm_float_t *tmp;     /**< workspace for SSOR / IC0 / ILU0 (length A->n) */
    vm_ic0 ic;           /**< IC(0) factor when kind is IC0 */
    vm_ilu0 ilu;         /**< ILU(0) factor when kind is ILU0 */
    vm_amg amg;          /**< two-level AMG when kind is AMG */
} vm_prec;

/**
 * @brief Free preconditioner data.
 * @param p Preconditioner (can be NULL).
 */
static void prec_free(vm_prec *p)
{
    if (!p) {
        return;
    }
    free(p->diag);
    free(p->tmp);
    ic0_free(&p->ic);
    ilu0_free(&p->ilu);
    amg_free(&p->amg);
    p->diag = NULL;
    p->tmp = NULL;
}

/**
 * @brief Set up a left preconditioner for A.
 *
 * IC(0), ILU(0), or AMG breakdown falls back to Jacobi.
 *
 * @param p Output preconditioner.
 * @param A CSR matrix.
 * @param kind NONE, JACOBI, SSOR, IC0, ILU0, or AMG.
 *
 * @return true on success, false on allocation/setup failure.
 */
static bool prec_setup(vm_prec *p, const vm_spmat *A, const vm_ksp_prec_t kind)
{
    memset(p, 0, sizeof(*p));
    p->kind = VM_KSP_PREC_NONE;
    p->A = A;
    vm_spmat_init(&p->ic.L);
    vm_spmat_init(&p->ilu.LU);
    vm_spmat_init(&p->amg.Ac);
    vm_spmat_init(&p->amg.coarse_ilu.LU);
    if (kind == VM_KSP_PREC_NONE) {
        return true;
    }

    const int n = A->n;
    p->diag = malloc((size_t)n * sizeof(vm_float_t));
    if (!p->diag || !vm_spmat_diag(A, p->diag)) {
        prec_free(p);
        return false;
    }

    if (kind == VM_KSP_PREC_JACOBI) {
        p->kind = VM_KSP_PREC_JACOBI;
        return true;
    }

    p->tmp = malloc((size_t)n * sizeof(vm_float_t));
    if (!p->tmp) {
        prec_free(p);
        return false;
    }

    if (kind == VM_KSP_PREC_SSOR) {
        p->kind = VM_KSP_PREC_SSOR;
        return true;
    }

    if (kind == VM_KSP_PREC_IC0 && ic0_factor(&p->ic, A)) {
        p->kind = VM_KSP_PREC_IC0;
        return true;
    }

    if (kind == VM_KSP_PREC_ILU0 && ilu0_factor(&p->ilu, A)) {
        p->kind = VM_KSP_PREC_ILU0;
        return true;
    }

    if (kind == VM_KSP_PREC_AMG && amg_setup(&p->amg, A)) {
        p->kind = VM_KSP_PREC_AMG;
        return true;
    }

    /* IC(0), ILU(0), or AMG breakdown → Jacobi */
    p->kind = VM_KSP_PREC_JACOBI;
    return true;
}

/**
 * @brief Apply preconditioner: z ≈ M⁻¹ r.
 *
 * @param z Output vector.
 * @param p Preconditioner.
 * @param r Residual.
 */
static void prec_apply(vm_float_t *z, const vm_prec *p, const vm_float_t *r)
{
    const int n = p->A->n;
    switch (p->kind) {
    case VM_KSP_PREC_JACOBI:
        jacobi_apply(z, p->diag, r, n);
        break;
    case VM_KSP_PREC_SSOR:
        ssor_apply(z, p->A, p->diag, r, p->tmp);
        break;
    case VM_KSP_PREC_IC0:
        ic0_apply(z, &p->ic, r, p->tmp);
        break;
    case VM_KSP_PREC_ILU0:
        ilu0_apply(z, &p->ilu, r, p->tmp);
        break;
    case VM_KSP_PREC_AMG:
        amg_apply(z, &p->amg, r);
        break;
    default:
        vec_copy(z, r, n);
        break;
    }
}

/**
 * @brief Fill KSP result info.
 *
 * @param info Output info (can be NULL).
 * @param iters Iteration count.
 * @param relres Relative residual.
 * @param ok Convergence flag.
 */
static void ksp_set(vm_ksp_info *info, const int iters, const vm_float_t relres, const bool ok)
{
    if (!info) {
        return;
    }
    info->iters = iters;
    info->rel_res = relres;
    info->ok = ok;
}

bool vm_cg(const vm_spmat *A, const vm_float_t *b, vm_float_t *x,
           vm_float_t tol, int max_iter, const vm_ksp_prec_t pre_cond, vm_ksp_info *info)
{
    ksp_set(info, 0, VM_F(0.0), false);
    if (!A || !A->row_ptr || !b || !x || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    if (max_iter <= 0) {
        max_iter = n;
    }

    if (tol <= VM_F(0.0)) {
        tol = VECMAT_EPSILON * (vm_float_t)n;
    }

    vm_float_t *r  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *z  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *p  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *ap = malloc((size_t)n * sizeof(vm_float_t));

    if (!r || !z || !p || !ap) {
        free(r);
        free(z);
        free(p);
        free(ap);
        return false;
    }

    vm_prec P;
    if (!prec_setup(&P, A, pre_cond)) {
        free(r);
        free(z);
        free(p);
        free(ap);
        return false;
    }

    vm_spmv(ap, A, x);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - ap[i];
    }

    const vm_float_t rhs_norm = vec_norm2(b, n);
    const vm_float_t scale = (rhs_norm > VECMAT_EPSILON) ? rhs_norm : VM_F(1.0);
    vm_float_t res_norm = vec_norm2(r, n);

    if (res_norm / scale <= tol) {
        ksp_set(info, 0, res_norm / scale, true);
        prec_free(&P);
        free(r);
        free(z);
        free(p);
        free(ap);
        return true;
    }

    prec_apply(z, &P, r);
    vec_copy(p, z, n);
    vm_float_t rz = vec_dot(r, z, n);

    int it = 0;
    bool ok = false;
    for (it = 1; it <= max_iter; ++it) {
        vm_spmv(ap, A, p);
        const vm_float_t pap = vec_dot(p, ap, n);
        const vm_float_t p_norm2 = vec_dot(p, p, n);
        if (VECMAT_FABS(pap) <= VECMAT_EPSILON * (p_norm2 + VECMAT_EPSILON)) {
            break;
        }

        const vm_float_t alpha = rz / pap;
        vm_axpy(x, alpha, p, n);
        vm_axpy(r, -alpha, ap, n);
        res_norm = vec_norm2(r, n);
        if (res_norm / scale <= tol) {
            ok = true;
            break;
        }

        prec_apply(z, &P, r);

        const vm_float_t rz_new = vec_dot(r, z, n);
        if (VECMAT_FABS(rz) <= VECMAT_EPSILON * (VECMAT_FABS(rz_new) + VECMAT_EPSILON)) {
            break;
        }

        const vm_float_t beta = rz_new / rz;
        for (int i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    ksp_set(info, it, res_norm / scale, ok);
    prec_free(&P);
    free(r);
    free(z);
    free(p);
    free(ap);
    return ok;
}

bool vm_bicgstab(const vm_spmat *A, const vm_float_t *b, vm_float_t *x,
                 vm_float_t tol, int max_iter, const vm_ksp_prec_t pre_cond, vm_ksp_info *info)
{
    ksp_set(info, 0, VM_F(0.0), false);
    if (!A || !A->row_ptr || !b || !x || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    if (max_iter <= 0) {
        max_iter = 2 * n;
    }

    if (tol <= VM_F(0.0)) {
        tol = VECMAT_EPSILON * (vm_float_t)n;
    }

    vm_float_t *r  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *r0 = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *p  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *v  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *s  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *t  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *y  = malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *z  = malloc((size_t)n * sizeof(vm_float_t));
    if (!r || !r0 || !p || !v || !s || !t || !y || !z) {
        free(r);
        free(r0);
        free(p);
        free(v);
        free(s);
        free(t);
        free(y);
        free(z);
        return false;
    }

    vm_prec P;
    if (!prec_setup(&P, A, pre_cond)) {
        free(r);
        free(r0);
        free(p);
        free(v);
        free(s);
        free(t);
        free(y);
        free(z);
        return false;
    }

    vm_spmv(v, A, x);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - v[i];
    }
    vec_copy(r0, r, n);
    vec_zero(p, n);
    vec_zero(v, n);

    const vm_float_t rhs_norm = vec_norm2(b, n);
    const vm_float_t scale = (rhs_norm > VECMAT_EPSILON) ? rhs_norm : VM_F(1.0);
    vm_float_t res_norm = vec_norm2(r, n);
    if (res_norm / scale <= tol) {
        ksp_set(info, 0, res_norm / scale, true);
        prec_free(&P);
        free(r);
        free(r0);
        free(p);
        free(v);
        free(s);
        free(t);
        free(y);
        free(z);
        return true;
    }

    vm_float_t rho = VM_F(1.0);
    vm_float_t alpha = VM_F(1.0);
    vm_float_t omega = VM_F(1.0);
    int it = 0;
    bool ok = false;

    for (it = 1; it <= max_iter; ++it) {
        const vm_float_t rho_new = vec_dot(r0, r, n);
        if (VECMAT_FABS(rho_new) <= VECMAT_EPSILON) {
            break;
        }
        const vm_float_t beta = (rho_new / rho) * (alpha / omega);
        for (int i = 0; i < n; ++i) {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        prec_apply(y, &P, p);
        vm_spmv(v, A, y);
        const vm_float_t r0v = vec_dot(r0, v, n);
        if (VECMAT_FABS(r0v) <= VECMAT_EPSILON) {
            break;
        }
        alpha = rho_new / r0v;
        for (int i = 0; i < n; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        if (vec_norm2(s, n) / scale <= tol) {
            vm_axpy(x, alpha, y, n);
            res_norm = vec_norm2(s, n);
            ok = true;
            break;
        }
        prec_apply(z, &P, s);
        vm_spmv(t, A, z);
        const vm_float_t tt = vec_dot(t, t, n);
        if (VECMAT_FABS(tt) <= VECMAT_EPSILON) {
            break;
        }
        omega = vec_dot(t, s, n) / tt;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }
        res_norm = vec_norm2(r, n);
        if (res_norm / scale <= tol) {
            ok = true;
            break;
        }
        if (VECMAT_FABS(omega) <= VECMAT_EPSILON) {
            break;
        }
        rho = rho_new;
    }

    ksp_set(info, it, res_norm / scale, ok);
    prec_free(&P);
    free(r);
    free(r0);
    free(p);
    free(v);
    free(s);
    free(t);
    free(y);
    free(z);
    return ok;
}

/**
 * @brief Overflow-safe hypot of two scalars.
 */
static vm_float_t vec_hypot(const vm_float_t a, const vm_float_t b)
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
 * @brief Column `j` of a packed `n × (m+1)` Krylov basis.
 */
static vm_float_t *gmres_col(vm_float_t *V, const int n, const int j)
{
    return V + (size_t)j * (size_t)n;
}

/**
 * @brief True residual `r = b - A x` and its Euclidean norm.
 */
static vm_float_t gmres_residual(vm_float_t *r, const vm_spmat *A, const vm_float_t *b,
                                 const vm_float_t *x, vm_float_t *ax)
{
    const int n = A->n;
    vm_spmv(ax, A, x);
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - ax[i];
    }
    return vec_norm2(r, n);
}

bool vm_gmres(const vm_spmat *A, const vm_float_t *b, vm_float_t *x,
              vm_float_t tol, int max_iter, int restart, const vm_ksp_prec_t pre_cond,
              vm_ksp_info *info)
{
    ksp_set(info, 0, VM_F(0.0), false);
    if (!A || !A->row_ptr || !b || !x || A->n <= 0) {
        return false;
    }

    const int n = A->n;
    if (max_iter <= 0) {
        max_iter = n;
    }

    if (tol <= VM_F(0.0)) {
        tol = VECMAT_EPSILON * (vm_float_t)n;
    }

    if (restart <= 0) {
        restart = (n < 30) ? n : 30;
    }

    if (restart > n) {
        restart = n;
    }

    vm_float_t *r = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *z = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *w = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *ax = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    vm_float_t *V = (vm_float_t *)malloc((size_t)n * (size_t)(restart + 1) * sizeof(vm_float_t));
    vm_float_t *H = (vm_float_t *)malloc((size_t)(restart + 1) * (size_t)restart * sizeof(vm_float_t));
    vm_float_t *cs = (vm_float_t *)malloc((size_t)restart * sizeof(vm_float_t));
    vm_float_t *sn = (vm_float_t *)malloc((size_t)restart * sizeof(vm_float_t));
    vm_float_t *g = (vm_float_t *)malloc((size_t)(restart + 1) * sizeof(vm_float_t));
    vm_float_t *yc = (vm_float_t *)malloc((size_t)restart * sizeof(vm_float_t));
    if (!r || !z || !w || !ax || !V || !H || !cs || !sn || !g || !yc) {
        free(r);
        free(z);
        free(w);
        free(ax);
        free(V);
        free(H);
        free(cs);
        free(sn);
        free(g);
        free(yc);
        return false;
    }

    vm_prec P;
    if (!prec_setup(&P, A, pre_cond)) {
        free(r);
        free(z);
        free(w);
        free(ax);
        free(V);
        free(H);
        free(cs);
        free(sn);
        free(g);
        free(yc);
        return false;
    }

    const vm_float_t rhs_norm = vec_norm2(b, n);
    const vm_float_t scale = (rhs_norm > VECMAT_EPSILON) ? rhs_norm : VM_F(1.0);
    vm_float_t res_norm = gmres_residual(r, A, b, x, ax);
    if (res_norm / scale <= tol) {
        ksp_set(info, 0, res_norm / scale, true);
        prec_free(&P);
        free(r);
        free(z);
        free(w);
        free(ax);
        free(V);
        free(H);
        free(cs);
        free(sn);
        free(g);
        free(yc);
        return true;
    }

    int it = 0;
    bool ok = false;
    while (it < max_iter) {
        prec_apply(z, &P, r);
        const vm_float_t beta = vec_norm2(z, n);
        if (!(beta > VM_F(0.0)) || !isfinite(beta)) {
            break;
        }

        vm_float_t *v0 = gmres_col(V, n, 0);
        const vm_float_t inv_beta = VM_F(1.0) / beta;
        for (int i = 0; i < n; ++i) {
            v0[i] = z[i] * inv_beta;
        }

        for (int i = 0; i <= restart; ++i) {
            g[i] = VM_F(0.0);
        }
        g[0] = beta;

        int cols = 0;
        bool cycle_done = false;
        for (int j = 0; j < restart && it < max_iter; ++j) {
            vm_spmv(w, A, gmres_col(V, n, j));
            prec_apply(z, &P, w);

            for (int i = 0; i <= j; ++i) {
                const vm_float_t hij = vec_dot(z, gmres_col(V, n, i), n);
                H[i + j * (restart + 1)] = hij;
                vm_axpy(z, -hij, gmres_col(V, n, i), n);
            }

            const vm_float_t h_next = vec_norm2(z, n);
            H[(j + 1) + j * (restart + 1)] = h_next;
            if (h_next > VM_F(0.0) && isfinite(h_next)) {
                vm_float_t *vnext = gmres_col(V, n, j + 1);
                const vm_float_t inv = VM_F(1.0) / h_next;
                for (int i = 0; i < n; ++i) {
                    vnext[i] = z[i] * inv;
                }
            }

            for (int i = 0; i < j; ++i) {
                const vm_float_t h0 = H[i + j * (restart + 1)];
                const vm_float_t h1 = H[(i + 1) + j * (restart + 1)];
                H[i + j * (restart + 1)] = cs[i] * h0 + sn[i] * h1;
                H[(i + 1) + j * (restart + 1)] = -sn[i] * h0 + cs[i] * h1;
            }

            const vm_float_t hjj = H[j + j * (restart + 1)];
            const vm_float_t hj1 = H[(j + 1) + j * (restart + 1)];
            const vm_float_t denom = vec_hypot(hjj, hj1);
            if (!(denom > VM_F(0.0)) || !isfinite(denom)) {
                break;
            }
            cs[j] = hjj / denom;
            sn[j] = hj1 / denom;
            H[j + j * (restart + 1)] = denom;
            H[(j + 1) + j * (restart + 1)] = VM_F(0.0);

            const vm_float_t g0 = g[j];
            g[j] = cs[j] * g0;
            g[j + 1] = -sn[j] * g0;

            ++it;
            cols = j + 1;
            if (VECMAT_FABS(g[j + 1]) / scale <= tol) {
                cycle_done = true;
                break;
            }
            if (!(h_next > VECMAT_EPSILON)) {
                cycle_done = true;
                break;
            }
        }

        if (cols <= 0) {
            break;
        }

        for (int i = cols - 1; i >= 0; --i) {
            vm_float_t s = g[i];
            for (int k = i + 1; k < cols; ++k) {
                s -= H[i + k * (restart + 1)] * yc[k];
            }
            const vm_float_t hii = H[i + i * (restart + 1)];
            if (VECMAT_FABS(hii) <= VECMAT_EPSILON) {
                yc[i] = VM_F(0.0);
            } else {
                yc[i] = s / hii;
            }
        }

        for (int j = 0; j < cols; ++j) {
            vm_axpy(x, yc[j], gmres_col(V, n, j), n);
        }

        res_norm = gmres_residual(r, A, b, x, ax);
        if (res_norm / scale <= tol) {
            ok = true;
            break;
        }
        if (!cycle_done && it >= max_iter) {
            break;
        }
    }

    ksp_set(info, it, res_norm / scale, ok);
    prec_free(&P);
    free(r);
    free(z);
    free(w);
    free(ax);
    free(V);
    free(H);
    free(cs);
    free(sn);
    free(g);
    free(yc);

    return ok;
}

/**
 * @brief Pointer to entry A(r, c) in column-major dense storage.
 *
 * @param m Dense matrix.
 * @param r Row index.
 * @param c Column index.
 *
 * @return Pointer to the entry.
 */
static vm_float_t *mat_at(const vm_mat *m, const int r, const int c)
{
    return &m->data[r + c * m->rows];
}

/**
 * @brief Left-looking Cholesky. Writes each lower entry once.
 *
 * Used for tiny orders that already fit in L1.
 *
 * @param A Square SPD matrix.
 * @return True on success.
 */
static bool chol_factor_left(vm_mat *A)
{
    const int n = A->rows;
    for (int j = 0; j < n; ++j) {
        vm_float_t d = *mat_at(A, j, j);
        for (int k = 0; k < j; ++k) {
            const vm_float_t ljk = *mat_at(A, j, k);
            d -= ljk * ljk;
        }

        if (d <= VECMAT_EPSILON) {
            return false;
        }

        d = VECMAT_SQRT(d);
        *mat_at(A, j, j) = d;
        for (int i = j + 1; i < n; ++i) {
            vm_float_t s = *mat_at(A, i, j);
            for (int k = 0; k < j; ++k) {
                s -= *mat_at(A, i, k) * *mat_at(A, j, k);
            }
            *mat_at(A, i, j) = s / d;
        }
    }
    return true;
}

/**
 * @brief Right-looking Cholesky of the trailing block `A[k0:k0+m, k0:k0+m]`.
 *
 * Only the lower triangle of that block is read or written.
 *
 * @param A Square matrix.
 * @param k0 First row and column of the block.
 * @param m Block order.
 *
 * @return True on success.
 */
static bool chol_factor_right(vm_mat *A, const int k0, const int m)
{
    const int n = A->rows;
    for (int j = 0; j < m; ++j) {
        vm_float_t *col_j = mat_at(A, k0 + j, k0 + j);
        const vm_float_t d = col_j[0];
        if (d <= VECMAT_EPSILON) {
            return false;
        }
        const vm_float_t root = VECMAT_SQRT(d);
        col_j[0] = root;
        const int rem = m - j - 1;
        if (rem <= 0) {
            continue;
        }
        vm_float_t *lj = col_j + 1;
        vm_scal(lj, VM_F(1.0) / root, rem);
        for (int c = 0; c < rem; ++c) {
            /* Start at the trailing diagonal so the strict upper triangle stays unread. */
            vm_axpy(mat_at(A, k0 + j + 1 + c, k0 + j + 1 + c), -lj[c], lj + c, rem - c);
        }
    }
    return true;
}

bool vm_chol_factor(vm_mat *A)
{
    if (!A || !A->data || A->rows <= 0 || A->rows != A->cols) {
        return false;
    }
    const int n = A->rows;
    if (n <= 16) {
        return chol_factor_left(A);
    }
    if (n <= 32) {
        return chol_factor_right(A, 0, n);
    }

    enum { CHOL_NB = 64 };
    const int nb = (n <= 96) ? 32 : CHOL_NB;
    vm_float_t diag_tmp[CHOL_NB * CHOL_NB];

    for (int k = 0; k < n; k += nb) {
        const int jb = (n - k < nb) ? (n - k) : nb;
        if (!chol_factor_right(A, k, jb)) {
            return false;
        }
        const int trail = n - k - jb;
        if (trail <= 0) {
            break;
        }

        /* L21 <- A21 * L11^{-T}: scale each panel column, then axpy the rest. */
        for (int j = 0; j < jb; ++j) {
            vm_float_t *col_j = mat_at(A, k + jb, k + j);
            vm_scal(col_j, VM_F(1.0) / *mat_at(A, k + j, k + j), trail);
            for (int c = j + 1; c < jb; ++c) {
                vm_axpy(mat_at(A, k + jb, k + c), -*mat_at(A, k + c, k + j), col_j, trail);
            }
        }

        /* Trailing SYRK on the lower triangle: A22 -= L21 L21^T. */
        for (int c = 0; c < trail; c += CHOL_NB) {
            const int cb = (trail - c < CHOL_NB) ? (trail - c) : CHOL_NB;
            vm_gemm(diag_tmp, cb,
                    mat_at(A, k + jb + c, k), n,
                    mat_at(A, k + jb + c, k), n,
                    cb, cb, jb,
                    VM_F(1.0), VM_F(0.0), false, true, VM_LAYOUT_COL_MAJOR);
            for (int j = 0; j < cb; ++j) {
                vm_float_t *dst = mat_at(A, k + jb + c + j, k + jb + c + j);
                const vm_float_t *src = diag_tmp + (size_t)j * (size_t)cb + (size_t)j;
                for (int i = 0; i < cb - j; ++i) {
                    dst[i] -= src[i];
                }
            }
            const int below = trail - c - cb;
            if (below > 0) {
                vm_gemm(mat_at(A, k + jb + c + cb, k + jb + c), n,
                        mat_at(A, k + jb + c + cb, k), n,
                        mat_at(A, k + jb + c, k), n,
                        below, cb, jb,
                        VM_F(-1.0), VM_F(1.0), false, true, VM_LAYOUT_COL_MAJOR);
            }
        }
    }
    return true;
}

/**
 * @brief Solve L Lᵀ x = b after `vm_chol_factor`.
 *
 * @param L Factored lower triangle from `vm_chol_factor`.
 * @param b Right-hand side (length n).
 * @param x Solution (length n).
 *
 * @return true on success, false on error.
 */
bool vm_chol_solve(const vm_mat *L, const vm_float_t *b, vm_float_t *x)
{
    if (!L || !L->data || !b || !x || L->rows <= 0 || L->rows != L->cols) {
        return false;
    }

    const int n = L->rows;
    for (int i = 0; i < n; ++i) {
        x[i] = b[i];
    }

    /* Forward: L y = b. After scaling y[j], update the remaining lower column. */
    for (int j = 0; j < n; ++j) {
        const vm_float_t d = *mat_at(L, j, j);
        if (VECMAT_FABS(d) <= VECMAT_EPSILON) {
            return false;
        }
        x[j] /= d;
        if (j + 1 < n) {
            vm_axpy(x + j + 1, -x[j], mat_at(L, j + 1, j), n - j - 1);
        }
    }

    /* Backsolve: Lᵀ x = y. Left-looking contiguous lower column of L. */
    for (int j = n - 1; j >= 0; --j) {
        vm_float_t s = x[j];
        if (j + 1 < n) {
            s -= vm_dot(mat_at(L, j + 1, j), x + j + 1, n - j - 1);
        }
        const vm_float_t d = *mat_at(L, j, j);
        if (VECMAT_FABS(d) <= VECMAT_EPSILON) {
            return false;
        }
        x[j] = s / d;
    }

    return true;
}
