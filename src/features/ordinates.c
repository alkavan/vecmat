// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vecmat.h>

#include "vecmat/ordinates.h"

static int grid_nz(const vm_grid3 g)
{
    return (g.nz > 0) ? g.nz : 1;
}

static bool grid_ok(const vm_grid3 g)
{
    const int nz = grid_nz(g);

    if (g.nx <= 0 || g.ny <= 0 || g.dx <= VM_F(0.0) || g.dy <= VM_F(0.0)) {
        return false;
    }

    if (nz > 1 && g.dz <= VM_F(0.0)) {
        return false;
    }

    return true;
}

static bool mul_i64(const int64_t a, const int64_t b, int64_t *out)
{
    if (a > 0 && b > VECMAT_INT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool add_i64(const int64_t a, const int64_t b, int64_t *out)
{
    if (b > 0 && a > VECMAT_INT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static vm_float_t bc_face(const vm_float_t *bc, const int face_cell,
                          const int m, const int nord)
{
    if (!bc) {
        return VM_F(0.0);
    }

    return bc[face_cell * nord + m];
}

vm_float_t vm_ordinates_phi(const vm_float_t *w, const vm_float_t *I, const int n)
{
    if (!w || !I || n <= 0) {
        return VM_F(0.0);
    }

    vm_float_t acc = VM_F(0.0);
    for (int m = 0; m < n; ++m) {
        acc += w[m] * I[m];
    }

    return acc;
}

bool vm_ordinates_current(vm_float_t *Jx, vm_float_t *Jy, vm_float_t *Jz,
                   const vm_float_t *mu, const vm_float_t *eta,
                   const vm_float_t *xi, const vm_float_t *w,
                   const vm_float_t *I, const int n)
{
    if (!Jx || !Jy || !Jz || !mu || !eta || !xi || !w || !I || n <= 0) {
        return false;
    }

    vm_float_t jx = VM_F(0.0);
    vm_float_t jy = VM_F(0.0);
    vm_float_t jz = VM_F(0.0);
    for (int m = 0; m < n; ++m) {
        const vm_float_t wI = w[m] * I[m];
        jx += mu[m] * wI;
        jy += eta[m] * wI;
        jz += xi[m] * wI;
    }

    *Jx = jx;
    *Jy = jy;
    *Jz = jz;
    return true;
}

vm_float_t vm_ordinates_diamond(const vm_float_t I_in, const vm_float_t Q,
                         const vm_float_t sigma, const vm_float_t mu,
                         const vm_float_t dx, vm_float_t *I_avg)
{
    if (dx <= VM_F(0.0) || sigma < VM_F(0.0) || mu == VM_F(0.0)) {
        if (I_avg) {
            *I_avg = VM_F(0.0);
        }
        return VM_F(0.0);
    }

    const vm_float_t a = VECMAT_FABS(mu) / dx;
    const vm_float_t avg = (VM_F(2.0) * a * I_in + Q) / (VM_F(2.0) * a + sigma);
    if (I_avg) {
        *I_avg = avg;
    }

    return VM_F(2.0) * avg - I_in;
}

vm_float_t vm_ordinates_step(const vm_float_t I_in, const vm_float_t Q,
                      const vm_float_t sigma, const vm_float_t mu,
                      const vm_float_t dx, vm_float_t *I_avg)
{
    if (dx <= VM_F(0.0) || sigma < VM_F(0.0) || mu == VM_F(0.0)) {
        if (I_avg) {
            *I_avg = VM_F(0.0);
        }
        return VM_F(0.0);
    }

    const vm_float_t s = dx / VECMAT_FABS(mu);
    if (sigma <= VM_F(0.0)) {
        if (I_avg) {
            *I_avg = I_in + Q * s * VM_F(0.5);
        }
        return I_in + Q * s;
    }

    const vm_float_t tau = vm_ray_tau(sigma, s);
    const vm_float_t S = Q / sigma;
    const vm_float_t T = vm_ray_transmit(tau);
    const vm_float_t I_out = I_in * T + vm_ray_emit(tau, S);
    if (I_avg) {
        if (tau > VM_RAY_TAU_CUTOFF) {
            *I_avg = S;
        } else if (tau <= VM_F(0.0)) {
            *I_avg = I_in + Q * s * VM_F(0.5);
        } else {
            *I_avg = S + (I_in - S) * (VM_F(1.0) - T) / tau;
        }
    }

    return I_out;
}

bool vm_ordinates_sweep_slab(vm_float_t *I, const vm_float_t *Q,
                      const vm_float_t *sigma, const vm_float_t *mu,
                      const int ncells, const int nord, const vm_float_t dx,
                      const vm_float_t *I_left, const vm_float_t *I_right)
{
    if (!I || !Q || !sigma || !mu || ncells <= 0 || nord <= 0 ||
        dx <= VM_F(0.0)) {
        return false;
    }

    for (int c = 0; c < ncells; ++c) {
        if (sigma[c] < VM_F(0.0)) {
            return false;
        }
    }

    for (int m = 0; m < nord; ++m) {
        if (mu[m] == VM_F(0.0)) {
            return false;
        }
    }

    for (int m = 0; m < nord; ++m) {
        if (mu[m] > VM_F(0.0)) {
            vm_float_t incoming = I_left ? I_left[m] : VM_F(0.0);
            for (int c = 0; c < ncells; ++c) {
                vm_float_t avg = VM_F(0.0);
                incoming = vm_ordinates_diamond(incoming, Q[c * nord + m], sigma[c],
                                         mu[m], dx, &avg);
                I[c * nord + m] = avg;
            }
        } else {
            vm_float_t incoming = I_right ? I_right[m] : VM_F(0.0);
            for (int c = ncells - 1; c >= 0; --c) {
                vm_float_t avg = VM_F(0.0);
                incoming = vm_ordinates_diamond(incoming, Q[c * nord + m], sigma[c],
                                         mu[m], dx, &avg);
                I[c * nord + m] = avg;
            }
        }
    }

    return true;
}

int vm_ordinates_sweep_work(const vm_grid3 g)
{
    if (!grid_ok(g)) {
        return 0;
    }

    const int nz = grid_nz(g);
    int64_t xfaces = 0;
    int64_t yfaces = 0;
    int64_t n = 0;

    if (!mul_i64((int64_t)g.nx + 1, g.ny, &xfaces) || !mul_i64(xfaces, nz, &xfaces)) {
        return 0;
    }
    if (!mul_i64(g.nx, (int64_t)g.ny + 1, &yfaces) || !mul_i64(yfaces, nz, &yfaces)) {
        return 0;
    }
    if (!add_i64(xfaces, yfaces, &n)) {
        return 0;
    }
    if (nz > 1) {
        int64_t zfaces = 0;
        if (!mul_i64(g.nx, g.ny, &zfaces) || !mul_i64(zfaces, (int64_t)nz + 1, &zfaces)) {
            return 0;
        }
        if (!add_i64(n, zfaces, &n)) {
            return 0;
        }
    }
    if (n <= 0 || n > VECMAT_INT_MAX) {
        return 0;
    }

    return (int)n;
}

bool vm_ordinates_sweep(vm_float_t *I, const vm_float_t *Q, const vm_float_t *sigma,
                 const vm_float_t *mu, const vm_float_t *eta,
                 const vm_float_t *xi, const int nord, const vm_grid3 g,
                 const vm_float_t *bc_x0, const vm_float_t *bc_x1,
                 const vm_float_t *bc_y0, const vm_float_t *bc_y1,
                 const vm_float_t *bc_z0, const vm_float_t *bc_z1,
                 vm_float_t *work, const int nwork)
{
    const int ncells = vm_grid_ncells(g);
    const int need = vm_ordinates_sweep_work(g);
    const int nz = grid_nz(g);
    const int use_z = (nz > 1);

    if (!I || !Q || !sigma || !mu || !eta || !xi || !work || nord <= 0 ||
        ncells <= 0 || need <= 0 || nwork < need || ncells > VECMAT_INT_MAX / nord) {
        return false;
    }

    for (int c = 0; c < ncells; ++c) {
        if (sigma[c] < VM_F(0.0)) {
            return false;
        }
    }

    vm_float_t *psi_x = work;
    vm_float_t *psi_y = work + (size_t)(((int64_t)g.nx + 1) * (int64_t)g.ny * (int64_t)nz);
    vm_float_t *psi_z = use_z
        ? (psi_y + (size_t)((int64_t)g.nx * ((int64_t)g.ny + 1) * (int64_t)nz))
        : NULL;

    for (int m = 0; m < nord; ++m) {
        const vm_float_t amu = VECMAT_FABS(mu[m]);
        const vm_float_t aeta = VECMAT_FABS(eta[m]);
        const vm_float_t axi = use_z ? VECMAT_FABS(xi[m]) : VM_F(0.0);
        const vm_float_t ax = amu / g.dx;
        const vm_float_t ay = aeta / g.dy;
        const vm_float_t az = use_z ? (axi / g.dz) : VM_F(0.0);

        memset(work, 0, (size_t)need * sizeof(vm_float_t));

        if (mu[m] > VM_F(0.0)) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < g.ny; ++j) {
                    psi_x[0 + (g.nx + 1) * (j + g.ny * k)] =
                        bc_face(bc_x0, j + g.ny * k, m, nord);
                }
            }
        } else if (mu[m] < VM_F(0.0)) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < g.ny; ++j) {
                    psi_x[g.nx + (g.nx + 1) * (j + g.ny * k)] =
                        bc_face(bc_x1, j + g.ny * k, m, nord);
                }
            }
        }

        if (eta[m] > VM_F(0.0)) {
            for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < g.nx; ++i) {
                    psi_y[i + g.nx * (0 + (g.ny + 1) * k)] =
                        bc_face(bc_y0, i + g.nx * k, m, nord);
                }
            }
        } else if (eta[m] < VM_F(0.0)) {
            for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < g.nx; ++i) {
                    psi_y[i + g.nx * (g.ny + (g.ny + 1) * k)] =
                        bc_face(bc_y1, i + g.nx * k, m, nord);
                }
            }
        }

        if (use_z) {
            if (xi[m] > VM_F(0.0)) {
                for (int j = 0; j < g.ny; ++j) {
                    for (int i = 0; i < g.nx; ++i) {
                        psi_z[i + g.nx * (j + g.ny * 0)] =
                            bc_face(bc_z0, i + g.nx * j, m, nord);
                    }
                }
            } else if (xi[m] < VM_F(0.0)) {
                for (int j = 0; j < g.ny; ++j) {
                    for (int i = 0; i < g.nx; ++i) {
                        psi_z[i + g.nx * (j + g.ny * nz)] =
                            bc_face(bc_z1, i + g.nx * j, m, nord);
                    }
                }
            }
        }

        const int i0 = (mu[m] >= VM_F(0.0)) ? 0 : (g.nx - 1);
        const int i1 = (mu[m] >= VM_F(0.0)) ? g.nx : -1;
        const int di = (mu[m] >= VM_F(0.0)) ? 1 : -1;
        const int j0 = (eta[m] >= VM_F(0.0)) ? 0 : (g.ny - 1);
        const int j1 = (eta[m] >= VM_F(0.0)) ? g.ny : -1;
        const int dj = (eta[m] >= VM_F(0.0)) ? 1 : -1;
        const int k0 = (!use_z || xi[m] >= VM_F(0.0)) ? 0 : (nz - 1);
        const int k1 = (!use_z || xi[m] >= VM_F(0.0)) ? nz : -1;
        const int dk = (!use_z || xi[m] >= VM_F(0.0)) ? 1 : -1;

        for (int k = k0; k != k1; k += dk) {
            for (int j = j0; j != j1; j += dj) {
                for (int i = i0; i != i1; i += di) {
                    const int ix_in = (mu[m] >= VM_F(0.0)) ? i : (i + 1);
                    const int ix_out = (mu[m] >= VM_F(0.0)) ? (i + 1) : i;
                    const int iy_in = (eta[m] >= VM_F(0.0)) ? j : (j + 1);
                    const int iy_out = (eta[m] >= VM_F(0.0)) ? (j + 1) : j;
                    const vm_float_t Ix =
                        psi_x[ix_in + (g.nx + 1) * (j + g.ny * k)];
                    const vm_float_t Iy =
                        psi_y[i + g.nx * (iy_in + (g.ny + 1) * k)];
                    vm_float_t Iz = VM_F(0.0);
                    if (use_z) {
                        const int iz_in = (xi[m] >= VM_F(0.0)) ? k : (k + 1);
                        Iz = psi_z[i + g.nx * (j + g.ny * iz_in)];
                    }

                    const int cell = vm_grid_cell(g, i, j, k);
                    const vm_float_t sig = sigma[cell];
                    const vm_float_t src = Q[cell * nord + m];
                    const vm_float_t den =
                        VM_F(2.0) * (ax + ay + az) + sig;
                    vm_float_t avg;
                    if (den <= VM_F(0.0)) {
                        avg = VM_F(0.0);
                    } else {
                        avg = (VM_F(2.0) * (ax * Ix + ay * Iy + az * Iz) + src) /
                              den;
                    }

                    I[cell * nord + m] = avg;
                    psi_x[ix_out + (g.nx + 1) * (j + g.ny * k)] =
                        VM_F(2.0) * avg - Ix;
                    psi_y[i + g.nx * (iy_out + (g.ny + 1) * k)] =
                        VM_F(2.0) * avg - Iy;
                    if (use_z) {
                        const int iz_out = (xi[m] >= VM_F(0.0)) ? (k + 1) : k;
                        psi_z[i + g.nx * (j + g.ny * iz_out)] =
                            VM_F(2.0) * avg - Iz;
                    }
                }
            }
        }
    }

    return true;
}
