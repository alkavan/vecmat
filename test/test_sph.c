// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <vecmat.h>

#include "unitest.h"

static vm_float_t integrate_1d(const int kernel)
{
    const vm_float_t h = VM_F(1.0);
    const int n = 4000;
    const vm_float_t lo = VM_F(-2.0) * h;
    const vm_float_t dx = (VM_F(4.0) * h) / (vm_float_t)n;
    vm_float_t acc = VM_F(0.0);
    for (int i = 0; i < n; ++i) {
        const vm_float_t r = lo + (vm_float_t)i * dx + VM_F(0.5) * dx;
        acc += vm_sph_w(r, h, 1, kernel) * dx;
    }
    return acc;
}

static vm_float_t integrate_2d(const int kernel)
{
    const vm_float_t h = VM_F(1.0);
    const int n = 200;
    const vm_float_t lo = VM_F(-2.0) * h;
    const vm_float_t dx = (VM_F(4.0) * h) / (vm_float_t)n;
    vm_float_t acc = VM_F(0.0);
    for (int j = 0; j < n; ++j) {
        const vm_float_t y = lo + (vm_float_t)j * dx + VM_F(0.5) * dx;
        for (int i = 0; i < n; ++i) {
            const vm_float_t x = lo + (vm_float_t)i * dx + VM_F(0.5) * dx;
            const vm_float_t r = VECMAT_SQRT(x * x + y * y);
            acc += vm_sph_w(r, h, 2, kernel) * dx * dx;
        }
    }
    return acc;
}

TEST_CASE(sph_kernel_integrates_to_one, "[sph]") {
    REQUIRE(VECMAT_EQ(integrate_1d(VM_SPH_CUBIC), VM_F(1.0), VM_F(1e-3)));
    REQUIRE(VECMAT_EQ(integrate_1d(VM_SPH_WENDLAND), VM_F(1.0), VM_F(1e-3)));
    REQUIRE(VECMAT_EQ(integrate_2d(VM_SPH_CUBIC), VM_F(1.0), VM_F(2e-2)));
    REQUIRE(VECMAT_EQ(integrate_2d(VM_SPH_WENDLAND), VM_F(1.0), VM_F(2e-2)));
}

TEST_CASE(sph_gradient_zero_at_origin, "[sph]") {
    REQUIRE(VECMAT_EQ(vm_sph_dw(VM_F(0.0), VM_F(1.0), 1, VM_SPH_CUBIC), VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_sph_dw(VM_F(0.0), VM_F(1.0), 2, VM_SPH_CUBIC), VM_F(0.0), EPSILON));
    REQUIRE(VECMAT_EQ(vm_sph_dw(VM_F(0.0), VM_F(1.0), 3, VM_SPH_WENDLAND), VM_F(0.0), EPSILON));
}

TEST_CASE(sph_empty_neighbor_is_self, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0) };
    const vm_float_t m[] = { VM_F(2.0) };
    const vm_float_t h = VM_F(1.0);
    const vm_float_t rho = vm_sph_density(x, NULL, NULL, m, 0, NULL, 0, h, 1, VM_SPH_CUBIC);
    const vm_float_t expect = m[0] * vm_sph_w(VM_F(0.0), h, 1, VM_SPH_CUBIC);
    REQUIRE(VECMAT_EQ(rho, expect, EPSILON * expect));
}

TEST_CASE(sph_coincident_particles, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.0) };
    const vm_float_t m[] = { VM_F(1.5), VM_F(2.5) };
    const int nb[] = { 1 };
    const vm_float_t h = VM_F(1.0);
    const vm_float_t rho = vm_sph_density(x, NULL, NULL, m, 0, nb, 1, h, 1, VM_SPH_WENDLAND);
    const vm_float_t w0 = vm_sph_w(VM_F(0.0), h, 1, VM_SPH_WENDLAND);
    REQUIRE(VECMAT_EQ(rho, (m[0] + m[1]) * w0, EPSILON * rho));
}

static vm_float_t expected_density(const vm_float_t *x, const vm_float_t *y,
                                   const vm_float_t *z, const vm_float_t *m,
                                   const int i, const int *neighbors, const int nn,
                                   const vm_float_t h, const int dim, const int kernel)
{
    vm_float_t rho = m[i] * vm_sph_w(VM_F(0.0), h, dim, kernel);
    for (int k = 0; k < nn; ++k) {
        const int j = neighbors[k];
        const vm_float_t dx = x[i] - x[j];
        const vm_float_t dy = (dim >= 2) ? (y[i] - y[j]) : VM_F(0.0);
        const vm_float_t dz = (dim >= 3) ? (z[i] - z[j]) : VM_F(0.0);
        const vm_float_t r = VECMAT_SQRT(dx * dx + dy * dy + dz * dz);
        rho += m[j] * vm_sph_w(r, h, dim, kernel);
    }
    return rho;
}

TEST_CASE(sph_density_multi_neighbor, "[sph]") {
    const int kernels[] = { VM_SPH_CUBIC, VM_SPH_WENDLAND };
    for (int ki = 0; ki < 2; ++ki) {
        const vm_float_t h = VM_F(1.0);
        const int kernel = kernels[ki];
        /* 1-D, nn = 5 (remainder) and 9 (lanes + rem for f32) */
        const vm_float_t x1[] = { VM_F(0.0), VM_F(0.3), VM_F(0.6), VM_F(0.9), VM_F(1.2),
                                  VM_F(-0.4), VM_F(-0.8), VM_F(1.5), VM_F(-1.1), VM_F(0.1) };
        const vm_float_t m1[] = { VM_F(1.0), VM_F(1.1), VM_F(0.9), VM_F(1.2), VM_F(0.8),
                                  VM_F(1.0), VM_F(1.3), VM_F(0.7), VM_F(1.1), VM_F(0.95) };
        const int nb5[] = { 1, 2, 3, 4, 5 };
        const int nb9[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        vm_float_t rho = vm_sph_density(x1, NULL, NULL, m1, 0, nb5, 5, h, 1, kernel);
        REQUIRE(VECMAT_EQ(rho, expected_density(x1, NULL, NULL, m1, 0, nb5, 5, h, 1, kernel), EPSILON * rho));
        rho = vm_sph_density(x1, NULL, NULL, m1, 0, nb9, 9, h, 1, kernel);
        REQUIRE(VECMAT_EQ(rho, expected_density(x1, NULL, NULL, m1, 0, nb9, 9, h, 1, kernel), EPSILON * rho));

        /* 2-D */
        const vm_float_t x2[] = { VM_F(0.0), VM_F(0.4), VM_F(-0.3), VM_F(0.2), VM_F(-0.5),
                                  VM_F(0.6), VM_F(-0.1), VM_F(0.7), VM_F(-0.4) };
        const vm_float_t y2[] = { VM_F(0.0), VM_F(0.2), VM_F(0.5), VM_F(-0.4), VM_F(0.1),
                                  VM_F(-0.3), VM_F(0.6), VM_F(0.0), VM_F(-0.2) };
        const vm_float_t m2[] = { VM_F(1.0), VM_F(1.0), VM_F(1.1), VM_F(0.9), VM_F(1.2),
                                  VM_F(0.8), VM_F(1.0), VM_F(1.3), VM_F(0.7) };
        const int nb2[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        rho = vm_sph_density(x2, y2, NULL, m2, 0, nb2, 8, h, 2, kernel);
        REQUIRE(VECMAT_EQ(rho, expected_density(x2, y2, NULL, m2, 0, nb2, 8, h, 2, kernel), EPSILON * rho));

        /* 3-D */
        const vm_float_t x3[] = { VM_F(0.0), VM_F(0.3), VM_F(-0.2), VM_F(0.4), VM_F(-0.1) };
        const vm_float_t y3[] = { VM_F(0.0), VM_F(0.1), VM_F(0.4), VM_F(-0.3), VM_F(0.2) };
        const vm_float_t z3[] = { VM_F(0.0), VM_F(-0.2), VM_F(0.3), VM_F(0.1), VM_F(-0.4) };
        const vm_float_t m3[] = { VM_F(1.0), VM_F(1.1), VM_F(0.9), VM_F(1.2), VM_F(0.8) };
        const int nb3[] = { 1, 2, 3, 4 };
        rho = vm_sph_density(x3, y3, z3, m3, 0, nb3, 4, h, 3, kernel);
        REQUIRE(VECMAT_EQ(rho, expected_density(x3, y3, z3, m3, 0, nb3, 4, h, 3, kernel), EPSILON * rho));
    }
}

static void expected_pressure(vm_float_t *gx, vm_float_t *gy, vm_float_t *gz,
                              const vm_float_t *x, const vm_float_t *y, const vm_float_t *z,
                              const vm_float_t *m, const vm_float_t *rho, const vm_float_t *p,
                              const int i, const int *neighbors, const int nn,
                              const vm_float_t h, const int dim, const int kernel)
{
    *gx = VM_F(0.0);
    *gy = VM_F(0.0);
    if (gz) *gz = VM_F(0.0);
    const vm_float_t pi_term = p[i] / (rho[i] * rho[i]);
    for (int k = 0; k < nn; ++k) {
        const int j = neighbors[k];
        const vm_float_t dx = x[i] - x[j];
        const vm_float_t dy = (dim >= 2) ? (y[i] - y[j]) : VM_F(0.0);
        const vm_float_t dz = (dim >= 3) ? (z[i] - z[j]) : VM_F(0.0);
        const vm_float_t r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= VM_F(0.0)) continue;
        const vm_float_t r = VECMAT_SQRT(r2);
        const vm_float_t dw = vm_sph_dw(r, h, dim, kernel);
        const vm_float_t scale = m[j] * (pi_term + p[j] / (rho[j] * rho[j])) * dw / r;
        *gx += scale * dx;
        if (dim >= 2) *gy += scale * dy;
        if (dim >= 3 && gz) *gz += scale * dz;
    }
}

TEST_CASE(sph_pressure_grad_multi_neighbor, "[sph]") {
    const int kernels[] = { VM_SPH_CUBIC, VM_SPH_WENDLAND };
    for (int ki = 0; ki < 2; ++ki) {
        const vm_float_t h = VM_F(1.0);
        const int kernel = kernels[ki];
        const vm_float_t x[] = { VM_F(0.0), VM_F(0.5), VM_F(-0.4), VM_F(0.3), VM_F(-0.6),
                                 VM_F(0.2), VM_F(-0.1), VM_F(0.7), VM_F(-0.3) };
        const vm_float_t y[] = { VM_F(0.0), VM_F(0.1), VM_F(0.3), VM_F(-0.2), VM_F(0.4),
                                 VM_F(-0.5), VM_F(0.2), VM_F(0.0), VM_F(-0.1) };
        const vm_float_t z[] = { VM_F(0.0), VM_F(-0.2), VM_F(0.1), VM_F(0.4), VM_F(-0.3),
                                 VM_F(0.2), VM_F(-0.4), VM_F(0.1), VM_F(0.3) };
        const vm_float_t m[] = { VM_F(1.0), VM_F(1.1), VM_F(0.9), VM_F(1.2), VM_F(0.8),
                                 VM_F(1.0), VM_F(1.3), VM_F(0.7), VM_F(1.1) };
        const vm_float_t rho[] = { VM_F(1.2), VM_F(1.1), VM_F(1.3), VM_F(1.0), VM_F(1.4),
                                   VM_F(1.1), VM_F(1.2), VM_F(0.9), VM_F(1.3) };
        const vm_float_t p[] = { VM_F(0.5), VM_F(0.4), VM_F(0.6), VM_F(0.3), VM_F(0.7),
                                 VM_F(0.5), VM_F(0.4), VM_F(0.6), VM_F(0.3) };
        const int nb[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        vm_float_t gx, gy, gz, egx, egy, egz;
        bool ok = vm_sph_pressure_grad(&gx, &gy, &gz, x, y, z, m, rho, p, 0, nb, 8, h, 3, kernel);
        REQUIRE(ok);
        expected_pressure(&egx, &egy, &egz, x, y, z, m, rho, p, 0, nb, 8, h, 3, kernel);
        REQUIRE(VECMAT_EQ(gx, egx, EPSILON * VECMAT_FABS(egx) + EPSILON));
        REQUIRE(VECMAT_EQ(gy, egy, EPSILON * VECMAT_FABS(egy) + EPSILON));
        REQUIRE(VECMAT_EQ(gz, egz, EPSILON * VECMAT_FABS(egz) + EPSILON));

        /* 1-D case with remainder */
        ok = vm_sph_pressure_grad(&gx, &gy, NULL, x, NULL, NULL, m, rho, p, 0, nb, 5, h, 1, kernel);
        REQUIRE(ok);
        expected_pressure(&egx, &egy, NULL, x, NULL, NULL, m, rho, p, 0, nb, 5, h, 1, kernel);
        REQUIRE(VECMAT_EQ(gx, egx, EPSILON * VECMAT_FABS(egx) + EPSILON));
    }
}

TEST_CASE(sph_pressure_bad_density, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.5), VM_F(0.3), VM_F(0.4), VM_F(0.2),
                             VM_F(0.6), VM_F(0.1), VM_F(0.7), VM_F(0.8) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0),
                             VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    const vm_float_t rho[] = { VM_F(1.0), VM_F(1.1), VM_F(1.2), VM_F(0.0), VM_F(1.0),
                               VM_F(1.3), VM_F(1.1), VM_F(1.0), VM_F(1.2) };
    const vm_float_t p[] = { VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0),
                             VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    const int nb[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    vm_float_t gx, gy;
    const bool ok = vm_sph_pressure_grad(&gx, &gy, NULL, x, NULL, NULL, m, rho, p,
                                         0, nb, 8, VM_F(1.0), 1, VM_SPH_CUBIC);
    REQUIRE(!ok);
}

static int brute_neighbors(int *out, const vm_float_t *x, const vm_float_t *y,
                           const vm_float_t *z, const int n, const int i,
                           const vm_float_t support, const int dim)
{
    const vm_float_t support2 = support * support;
    int c = 0;
    for (int j = 0; j < n; ++j) {
        if (j == i) {
            continue;
        }
        const vm_float_t dx = x[i] - x[j];
        vm_float_t r2 = dx * dx;
        if (dim >= 2) {
            const vm_float_t dy = y[i] - y[j];
            r2 += dy * dy;
        }
        if (dim >= 3) {
            const vm_float_t dz = z[i] - z[j];
            r2 += dz * dz;
        }
        if (r2 < support2) {
            out[c++] = j;
        }
    }
    return c;
}

static int contains(const int *a, const int n, const int v)
{
    for (int i = 0; i < n; ++i) {
        if (a[i] == v) {
            return 1;
        }
    }
    return 0;
}

TEST_CASE(sph_grid_fit_and_bin, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.4), VM_F(1.2), VM_F(0.1) };
    const vm_float_t y[] = { VM_F(0.0), VM_F(0.2), VM_F(0.9), VM_F(-0.3) };
    const vm_float_t cell = VM_F(0.5);
    vm_sph_grid g;
    REQUIRE(vm_sph_grid_fit(&g, x, y, NULL, 4, cell, 2));
    REQUIRE(g.nx >= 1);
    REQUIRE(g.ny >= 1);
    REQUIRE(g.nz == 1);
    REQUIRE(g.x0 == VM_F(0.0));
    REQUIRE(g.y0 == VM_F(-0.3));

    const int ncells = vm_sph_ncells(&g);
    REQUIRE(ncells == g.nx * g.ny * g.nz);
    int cell_of[4];
    int cell_offsets[64];
    int cell_particles[4];
    REQUIRE(ncells + 1 <= 64);
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, x, y, NULL, 4, &g, 2));
    REQUIRE(cell_offsets[0] == 0);
    REQUIRE(cell_offsets[ncells] == 4);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(cell_of[i] >= 0);
        REQUIRE(cell_of[i] < ncells);
    }
}

TEST_CASE(sph_neighbor_lists_match_brute, "[sph]") {
    const vm_float_t h = VM_F(1.0);
    const vm_float_t support = VM_F(2.0) * h;
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.5), VM_F(1.5), VM_F(3.5), VM_F(0.2) };
    const vm_float_t y[] = { VM_F(0.0), VM_F(0.1), VM_F(-0.4), VM_F(0.0), VM_F(0.3) };
    const vm_float_t z[] = { VM_F(0.0), VM_F(0.2), VM_F(0.1), VM_F(-0.2), VM_F(-0.1) };
    for (int di = 0; di < 3; ++di) {
        const int dims[] = { 1, 2, 3 };
        const int n = 5;
        const int dim = dims[di];
        vm_sph_grid g;
        REQUIRE(vm_sph_grid_fit(&g, x, y, z, n, support, dim));
        const int n_cells = vm_sph_ncells(&g);
        int cell_of[5];
        int cell_offsets[128];
        int cell_particles[5];
        REQUIRE(n_cells + 1 <= 128);
        REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, x, y, z, n, &g, dim));

        int nn[5];
        const int total = vm_sph_neighbor_count(nn, x, y, z, n, &g,
                                                 cell_offsets, cell_particles,
                                                 support, dim);
        REQUIRE(total >= 0);
        int offsets[6];
        REQUIRE(vm_sph_prefix(offsets, nn, n) == total);
        int neighbors[64];
        REQUIRE(total <= 64);
        REQUIRE(vm_sph_neighbor_fill(neighbors, offsets, x, y, z, n, &g,
                                      cell_offsets, cell_particles, support, dim));

        for (int i = 0; i < n; ++i) {
            int brute[5];
            const int bc = brute_neighbors(brute, x, y, z, n, i, support, dim);
            REQUIRE(nn[i] == bc);
            REQUIRE(offsets[i + 1] - offsets[i] == bc);
            for (int k = 0; k < bc; ++k) {
                REQUIRE(contains(neighbors + offsets[i], bc, brute[k]));
            }
            for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
                REQUIRE(neighbors[k] != i);
            }
        }
    }
}

TEST_CASE(sph_neighbor_list_feeds_density, "[sph]") {
    const vm_float_t h = VM_F(1.0);
    const vm_float_t support = VM_F(2.0) * h;
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.4), VM_F(0.9), VM_F(1.6) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.2), VM_F(0.8), VM_F(1.1) };
    const int n = 4;
    vm_sph_grid g;
    REQUIRE(vm_sph_grid_fit(&g, x, NULL, NULL, n, support, 1));
    int cell_of[4], cell_offsets[32], cell_particles[4], nn[4], offsets[5];
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, x, NULL, NULL, n, &g, 1));
    const int total = vm_sph_neighbor_count(nn, x, NULL, NULL, n, &g,
                                             cell_offsets, cell_particles, support, 1);
    REQUIRE(vm_sph_prefix(offsets, nn, n) == total);
    int neighbors[16];
    REQUIRE(vm_sph_neighbor_fill(neighbors, offsets, x, NULL, NULL, n, &g,
                                  cell_offsets, cell_particles, support, 1));
    for (int i = 0; i < n; ++i) {
        const vm_float_t rho = vm_sph_density(x, NULL, NULL, m, i,
                                               neighbors + offsets[i], nn[i],
                                               h, 1, VM_SPH_CUBIC);
        vm_float_t expect = m[i] * vm_sph_w(VM_F(0.0), h, 1, VM_SPH_CUBIC);
        for (int k = offsets[i]; k < offsets[i + 1]; ++k) {
            const int j = neighbors[k];
            const vm_float_t r = VECMAT_FABS(x[i] - x[j]);
            expect += m[j] * vm_sph_w(r, h, 1, VM_SPH_CUBIC);
        }
        REQUIRE(VECMAT_EQ(rho, expect, EPSILON * expect + EPSILON));
    }
}

TEST_CASE(sph_neighbor_rejects_bad_input, "[sph]") {
    vm_sph_grid g;
    REQUIRE(!vm_sph_grid_fit(&g, NULL, NULL, NULL, 1, VM_F(1.0), 1));
    REQUIRE(!vm_sph_grid_fit(&g, NULL, NULL, NULL, 0, VM_F(1.0), 1));
    const vm_float_t x[] = { VM_F(0.0) };
    REQUIRE(!vm_sph_grid_fit(&g, x, NULL, NULL, 1, VM_F(0.0), 1));
    REQUIRE(!vm_sph_grid_fit(&g, x, NULL, NULL, 1, VM_F(1.0), 0));
    REQUIRE(vm_sph_ncells(NULL) == 0);
}

TEST_CASE(sph_ncells_rejects_overflow, "[sph]") {
    vm_sph_grid g = {
        .x0 = VM_F(0.0),
        .y0 = VM_F(0.0),
        .z0 = VM_F(0.0),
        .cell = VM_F(1.0),
        .nx = 65538,
        .ny = 65535,
        .nz = 1
    };
    REQUIRE(vm_sph_ncells(&g) == 0);

    const vm_float_t x[3] = { VM_F(0.0), VM_F(0.5), VM_F(65538.0) };
    const vm_float_t y[3] = { VM_F(0.0), VM_F(1.5), VM_F(65535.0) };
    REQUIRE(!vm_sph_grid_fit(&g, x, y, NULL, 3, VM_F(1.0), 2));
}

TEST_CASE(sph_grid_fit_rejects_unrepresentable_axis, "[sph]") {
    vm_sph_grid g;
    const vm_float_t far_x[2] = { VM_F(0.0), VM_F(4.0e9) };
    REQUIRE(!vm_sph_grid_fit(&g, far_x, NULL, NULL, 2, VM_F(1.0), 1));

    const vm_float_t x[2] = { VM_F(0.0), VM_F(1.0) };
    REQUIRE(!vm_sph_grid_fit(&g, x, NULL, NULL, 2, (vm_float_t)NAN, 1));
    REQUIRE(!vm_sph_grid_fit(&g, x, NULL, NULL, 2, (vm_float_t)INFINITY, 1));
    REQUIRE(!vm_sph_grid_fit(&g, x, NULL, NULL, 2, VM_F(1.0e-30), 1));
    REQUIRE(vm_sph_grid_fit(&g, x, NULL, NULL, 2, VM_F(1.0), 1));
}

TEST_CASE(sph_bin_rejects_outside_and_nonfinite, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.4), VM_F(1.2), VM_F(0.1) };
    const vm_float_t y[] = { VM_F(0.0), VM_F(0.2), VM_F(0.9), VM_F(0.3) };
    vm_sph_grid g;
    REQUIRE(vm_sph_grid_fit(&g, x, y, NULL, 4, VM_F(0.5), 2));

    const int ncells = vm_sph_ncells(&g);
    REQUIRE(ncells > 0);
    int cell_of[5];
    int cell_offsets[64];
    int cell_particles[5];
    REQUIRE(ncells + 1 <= 64);

    vm_float_t px[5] = { VM_F(0.0), VM_F(0.4), VM_F(1.2), VM_F(0.1), VM_F(0.1) };
    vm_float_t py[5] = { VM_F(0.0), VM_F(0.2), VM_F(0.9), VM_F(0.3), VM_F(1.0e10) };
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);
    REQUIRE(cell_of[0] >= 0);

    px[4] = VM_F(1.0e10);
    py[4] = VM_F(0.2);
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);

    px[4] = VM_F(0.1);
    py[4] = (vm_float_t)INFINITY;
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);

    py[4] = (vm_float_t)NAN;
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);

    px[4] = (vm_float_t)NAN;
    py[4] = VM_F(0.2);
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);

    /* Far edge of the last cell stays inside; past that edge is outside. */
    px[4] = g.x0 + (vm_float_t)g.nx * g.cell;
    py[4] = VM_F(0.2);
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] >= 0);
    REQUIRE(cell_of[4] < ncells);

    px[4] = g.x0 + (vm_float_t)g.nx * g.cell + VM_F(0.01);
    REQUIRE(vm_sph_bin(cell_of, cell_offsets, cell_particles, px, py, NULL, 5, &g, 2));
    REQUIRE(cell_of[4] == -1);
}

TEST_CASE(sph_neighbor_totals_reject_overflow, "[sph]") {
    /* Prefix overflow is the same int64 sum neighbor_count uses. A 65537-particle
     * all-pairs search overflows that sum, but it is O(n^2) and does not belong
     * in the default suite. */
    int counts_ok[] = { VECMAT_INT_MAX };
    int offsets_ok[2];
    REQUIRE(vm_sph_prefix(offsets_ok, counts_ok, 1) == VECMAT_INT_MAX);
    REQUIRE(offsets_ok[0] == 0);
    REQUIRE(offsets_ok[1] == VECMAT_INT_MAX);

    int counts_overflow[] = { VECMAT_INT_MAX, 1 };
    int offsets_overflow[3];
    REQUIRE(vm_sph_prefix(offsets_overflow, counts_overflow, 2) == -1);

    const vm_float_t xs[] = { VM_F(0.0), VM_F(0.4), VM_F(0.9), VM_F(1.6) };
    const int ns = 4;
    vm_sph_grid gs;
    REQUIRE(vm_sph_grid_fit(&gs, xs, NULL, NULL, ns, VM_F(2.0), 1));
    int cell_of_s[4], cell_offsets_s[32], cell_particles_s[4], nn_s[4], offsets_s[5];
    REQUIRE(vm_sph_bin(cell_of_s, cell_offsets_s, cell_particles_s, xs, NULL, NULL, ns, &gs, 1));
    const int total = vm_sph_neighbor_count(nn_s, xs, NULL, NULL, ns, &gs,
                                            cell_offsets_s, cell_particles_s, VM_F(2.0), 1);
    REQUIRE(total >= 0);
    REQUIRE(vm_sph_prefix(offsets_s, nn_s, ns) == total);
    int neighbors_s[16];
    REQUIRE(total <= 16);
    REQUIRE(vm_sph_neighbor_fill(neighbors_s, offsets_s, xs, NULL, NULL, ns, &gs,
                                 cell_offsets_s, cell_particles_s, VM_F(2.0), 1));

    /* A wrapped exclusive prefix stores a negative begin or an end past offsets[n]. */
    int wrapped[5] = { 0, 2, -1, 4, 6 };
    REQUIRE(!vm_sph_neighbor_fill(neighbors_s, wrapped, xs, NULL, NULL, ns, &gs,
                                  cell_offsets_s, cell_particles_s, VM_F(2.0), 1));
    int past_end[5] = { 0, 2, 4, 6, 5 };
    REQUIRE(!vm_sph_neighbor_fill(neighbors_s, past_end, xs, NULL, NULL, ns, &gs,
                                  cell_offsets_s, cell_particles_s, VM_F(2.0), 1));
    int negative_last[5] = { 0, 1, 2, 3, -1 };
    REQUIRE(!vm_sph_neighbor_fill(neighbors_s, negative_last, xs, NULL, NULL, ns, &gs,
                                  cell_offsets_s, cell_particles_s, VM_F(2.0), 1));
}

TEST_CASE(sph_continuity_approaching, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(1.0) };
    const vm_float_t vx[] = { VM_F(1.0), VM_F(-1.0) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0) };
    const int nb[] = { 1 };
    const vm_float_t h = VM_F(1.0);
    const vm_float_t rate = vm_sph_continuity(x, NULL, NULL, vx, NULL, NULL, m,
                                              0, nb, 1, h, 1, VM_SPH_CUBIC);
    const vm_float_t r = VM_F(1.0);
    const vm_float_t expect = m[1] * (vx[0] - vx[1]) * (x[0] - x[1])
                            * vm_sph_dw(r, h, 1, VM_SPH_CUBIC) / r;
    REQUIRE(VECMAT_EQ(rate, expect, EPSILON * VECMAT_FABS(expect) + EPSILON));
    REQUIRE(rate > VM_F(0.0));
    REQUIRE(vm_sph_continuity(x, NULL, NULL, vx, NULL, NULL, m,
                              0, NULL, 0, h, 1, VM_SPH_CUBIC) == VM_F(0.0));
}

TEST_CASE(sph_viscosity_opposes_shear, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(1.0) };
    const vm_float_t vx[] = { VM_F(1.0), VM_F(0.0) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t rho[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t mu[] = { VM_F(0.1), VM_F(0.1) };
    const int nb[] = { 1 };
    vm_float_t ax, ay;
    REQUIRE(vm_sph_viscosity(&ax, &ay, NULL, x, NULL, NULL, vx, NULL, NULL,
                             m, rho, mu, 0, nb, 1, VM_F(1.0), VM_F(0.01),
                             1, VM_SPH_CUBIC));
    REQUIRE(ax < VM_F(0.0));
    REQUIRE(ay == VM_F(0.0));
}

TEST_CASE(sph_pi_compression_only, "[sph]") {
    const vm_float_t pi = vm_sph_pi(VM_F(1.0), VM_F(-1.0),
                                    VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0),
                                    VM_F(1.0), VM_F(1.0), VM_F(2.0), VM_F(0.01));
    REQUIRE(pi > VM_F(0.0));
    REQUIRE(vm_sph_pi(VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0),
                      VM_F(1.0), VM_F(1.0), VM_F(1.0), VM_F(1.0),
                      VM_F(2.0), VM_F(0.01)) == VM_F(0.0));
}

TEST_CASE(sph_artvisc_slows_approach, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(1.0) };
    const vm_float_t vx[] = { VM_F(1.0), VM_F(-1.0) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t rho[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t c[] = { VM_F(1.0), VM_F(1.0) };
    const int nb[] = { 1 };
    vm_float_t ax, ay;
    REQUIRE(vm_sph_artvisc(&ax, &ay, NULL, x, NULL, NULL, vx, NULL, NULL,
                           m, rho, c, 0, nb, 1, VM_F(1.0), VM_F(1.0), VM_F(2.0),
                           VM_F(0.01), 1, VM_SPH_CUBIC));
    REQUIRE(ax < VM_F(0.0));
}

TEST_CASE(sph_xsph_pulls_toward_neighbor, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.5) };
    const vm_float_t vx[] = { VM_F(0.0), VM_F(2.0) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t rho[] = { VM_F(1.0), VM_F(1.0) };
    const int nb[] = { 1 };
    vm_float_t dvx, dvy;
    REQUIRE(vm_sph_xsph(&dvx, &dvy, NULL, x, NULL, NULL, vx, NULL, NULL,
                        m, rho, 0, nb, 1, VM_F(1.0), VM_F(0.5), 1, VM_SPH_CUBIC));
    const vm_float_t expect = VM_F(0.5) * m[1] / rho[1]
                            * vm_sph_w(VM_F(0.5), VM_F(1.0), 1, VM_SPH_CUBIC)
                            * (vx[1] - vx[0]);
    REQUIRE(VECMAT_EQ(dvx, expect, EPSILON * VECMAT_FABS(expect) + EPSILON));
    REQUIRE(dvx > VM_F(0.0));
}

TEST_CASE(sph_tensile_only_in_tension, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.5) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t rho[] = { VM_F(1.0), VM_F(1.0) };
    const vm_float_t pt[] = { VM_F(-1.0), VM_F(-1.0) };
    const vm_float_t pc[] = { VM_F(1.0), VM_F(1.0) };
    const int nb[] = { 1 };
    vm_float_t ax, ay;
    REQUIRE(vm_sph_tensile(&ax, &ay, NULL, x, NULL, NULL, m, rho, pt,
                           0, nb, 1, VM_F(1.0), VM_F(0.5), VM_F(0.2), 4,
                           1, VM_SPH_CUBIC));
    REQUIRE(ax < VM_F(0.0));
    REQUIRE(vm_sph_tensile(&ax, &ay, NULL, x, NULL, NULL, m, rho, pc,
                           0, nb, 1, VM_F(1.0), VM_F(0.5), VM_F(0.2), 4,
                           1, VM_SPH_CUBIC));
    REQUIRE(ax == VM_F(0.0));
}

TEST_CASE(sph_wall_repels_inside_cutoff, "[sph]") {
    vm_float_t ax, ay, az;
    REQUIRE(vm_sph_wall(&ax, &ay, &az, VM_F(0.25), VM_F(0.0), VM_F(0.0),
                        VM_F(0.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(1.0)));
    REQUIRE(ax > VM_F(0.0));
    REQUIRE(ay == VM_F(0.0));
    REQUIRE(vm_sph_wall(&ax, &ay, &az, VM_F(2.0), VM_F(0.0), VM_F(0.0),
                        VM_F(0.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(1.0)));
    REQUIRE(ax == VM_F(0.0));
    REQUIRE(vm_sph_wall(&ax, &ay, &az, VM_F(-0.5), VM_F(0.0), VM_F(0.0),
                        VM_F(0.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(0.0), VM_F(0.0),
                        VM_F(1.0), VM_F(1.0)));
    REQUIRE(ax == VM_F(0.0));
}

TEST_CASE(sph_boundary_repels_inside_r0, "[sph]") {
    const vm_float_t x[] = { VM_F(0.0), VM_F(0.5), VM_F(3.0) };
    const vm_float_t m[] = { VM_F(1.0), VM_F(1.0), VM_F(1.0) };
    const int near_b[] = { 1 };
    const int far_b[] = { 2 };
    vm_float_t ax, ay;
    REQUIRE(vm_sph_boundary(&ax, &ay, NULL, x, NULL, NULL, m, 0, near_b, 1,
                            VM_F(1.0), VM_F(1.0), 1));
    REQUIRE(ax < VM_F(0.0));
    REQUIRE(vm_sph_boundary(&ax, &ay, NULL, x, NULL, NULL, m, 0, far_b, 1,
                            VM_F(1.0), VM_F(1.0), 1));
    REQUIRE(ax == VM_F(0.0));
}

TEST_CASE(sph_artvisc_matches_pi, "[sph]") {
    enum { n = 10 };
    vm_float_t x[n], vx[n], m[n], rho[n], c[n];
    int nb[n - 1];
    for (int i = 0; i < n; ++i) {
        x[i] = VM_F(0.3) * (vm_float_t)i;
        vx[i] = (i % 2) ? VM_F(-0.4) : VM_F(0.4);
        m[i] = VM_F(1.0);
        rho[i] = VM_F(1.0);
        c[i] = VM_F(1.0);
        if (i > 0) {
            nb[i - 1] = i;
        }
    }
    const vm_float_t h = VM_F(1.0);
    vm_float_t ax, ay;
    REQUIRE(vm_sph_artvisc(&ax, &ay, NULL, x, NULL, NULL, vx, NULL, NULL,
                           m, rho, c, 0, nb, n - 1, h, VM_F(1.0), VM_F(2.0),
                           VM_F(0.01), 1, VM_SPH_CUBIC));
    vm_float_t expect = VM_F(0.0);
    for (int k = 0; k < n - 1; ++k) {
        const int j = nb[k];
        const vm_float_t dx = x[0] - x[j];
        const vm_float_t r = VECMAT_FABS(dx);
        if (r == VM_F(0.0)) {
            continue;
        }
        const vm_float_t vdot = (vx[0] - vx[j]) * dx;
        const vm_float_t pi = vm_sph_pi(r, vdot, rho[0], rho[j], c[0], c[j],
                                        h, VM_F(1.0), VM_F(2.0), VM_F(0.01));
        const vm_float_t dw = vm_sph_dw(r, h, 1, VM_SPH_CUBIC);
        expect += -m[j] * pi * dw / r * dx;
    }
    REQUIRE(VECMAT_EQ(ax, expect, EPSILON * VECMAT_FABS(expect) + EPSILON));
    rho[2] = VM_F(0.0);
    REQUIRE(!vm_sph_artvisc(&ax, &ay, NULL, x, NULL, NULL, vx, NULL, NULL,
                            m, rho, c, 0, nb, n - 1, h, VM_F(1.0), VM_F(2.0),
                            VM_F(0.01), 1, VM_SPH_CUBIC));
}

TEST_CASE(sph_forces_matches_split, "[sph]") {
    enum { n = 10 };
    vm_float_t x[n], vx[n], m[n], rho[n], p[n], c[n];
    int nb[n - 1];
    for (int i = 0; i < n; ++i) {
        x[i] = VM_F(0.3) * (vm_float_t)i;
        vx[i] = (i % 2) ? VM_F(-0.4) : VM_F(0.4);
        m[i] = VM_F(1.0);
        rho[i] = VM_F(1.0);
        p[i] = VM_F(0.5);
        c[i] = VM_F(1.0);
        if (i > 0) {
            nb[i - 1] = i;
        }
    }
    vm_float_t gx, gy, ax, ay, gx2, gy2, ax2, ay2;
    REQUIRE(vm_sph_forces(&gx, &gy, NULL, &ax, &ay, NULL,
                          x, NULL, NULL, vx, NULL, NULL, m, rho, p, c,
                          0, nb, n - 1, VM_F(1.0), VM_F(1.0), VM_F(2.0),
                          VM_F(0.01), 1, VM_SPH_CUBIC));
    REQUIRE(vm_sph_pressure_grad(&gx2, &gy2, NULL, x, NULL, NULL, m, rho, p,
                                 0, nb, n - 1, VM_F(1.0), 1, VM_SPH_CUBIC));
    REQUIRE(vm_sph_artvisc(&ax2, &ay2, NULL, x, NULL, NULL, vx, NULL, NULL,
                           m, rho, c, 0, nb, n - 1, VM_F(1.0), VM_F(1.0),
                           VM_F(2.0), VM_F(0.01), 1, VM_SPH_CUBIC));
    REQUIRE(VECMAT_EQ(gx, gx2, EPSILON));
    REQUIRE(VECMAT_EQ(ax, ax2, EPSILON * VECMAT_FABS(ax2) + EPSILON));
}

