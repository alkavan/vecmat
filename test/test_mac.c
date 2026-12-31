// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "unitest.h"

/* Scalar reference, local to this file. The library call may take the SIMD path. */

static int mac_nz(const vm_grid3 g)
{
    return (g.nz > 0) ? g.nz : 1;
}

static int mac_dim3(const vm_grid3 g)
{
    return g.nz > 1;
}

static bool mac_cell_solid(const uint8_t *solid, const vm_grid3 g,
                                  const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (!solid || i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= nz) {
        return false;
    }
    return solid[vm_grid_cell(g, i, j, k)] != 0;
}

static bool mac_u_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i - 1, j, k) || mac_cell_solid(solid, g, i, j, k);
}

static bool mac_v_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i, j - 1, k) || mac_cell_solid(solid, g, i, j, k);
}

static bool mac_w_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i, j, k - 1) || mac_cell_solid(solid, g, i, j, k);
}

static vm_float_t mac_u_at(const vm_float_t *u, const uint8_t *solid, const vm_grid3 g,
                                  const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (i < 0 || j < 0 || k < 0 || i > g.nx || j >= g.ny || k >= nz) {
        return VM_F(0.0);
    }

    if (mac_u_solid(solid, g, i, j, k)) {
        return VM_F(0.0);
    }

    return u[vm_mac_u(g, i, j, k)];
}

static vm_float_t mac_v_at(const vm_float_t *v, const uint8_t *solid, const vm_grid3 g,
                                  const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (i < 0 || j < 0 || k < 0 || i >= g.nx || j > g.ny || k >= nz) {
        return VM_F(0.0);
    }

    if (mac_v_solid(solid, g, i, j, k)) {
        return VM_F(0.0);
    }

    return v[vm_mac_v(g, i, j, k)];
}

static vm_float_t mac_w_at(const vm_float_t *w, const uint8_t *solid, const vm_grid3 g,
                                  const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (!w || i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k > nz) {
        return VM_F(0.0);
    }

    if (mac_w_solid(solid, g, i, j, k)) {
        return VM_F(0.0);
    }

    return w[vm_mac_w(g, i, j, k)];
}

static vm_float_t mac_lap_u(const vm_float_t *u, const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_x2 = (VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx);
    const vm_float_t inv_y2 = (VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy);
    const vm_float_t uc = u[vm_mac_u(g, i, j, k)];
    const vm_float_t x0 = (mac_u_at(u, solid, g, i - 1, j, k) - uc) * inv_x2;
    const vm_float_t x1 = (mac_u_at(u, solid, g, i + 1, j, k) - uc) * inv_x2;
    const vm_float_t y0 = (mac_u_at(u, solid, g, i, j - 1, k) - uc) * inv_y2;
    const vm_float_t y1 = (mac_u_at(u, solid, g, i, j + 1, k) - uc) * inv_y2;
    vm_float_t lap = (x0 + x1) + (y0 + y1);

    if (mac_dim3(g)) {
        const vm_float_t inv_z2 = (VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz);
        const vm_float_t z0 = (mac_u_at(u, solid, g, i, j, k - 1) - uc) * inv_z2;
        const vm_float_t z1 = (mac_u_at(u, solid, g, i, j, k + 1) - uc) * inv_z2;
        lap = lap + (z0 + z1);
    }

    return lap;
}

static vm_float_t mac_lap_v(const vm_float_t *v, const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_x2 = (VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx);
    const vm_float_t inv_y2 = (VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy);
    const vm_float_t vc = v[vm_mac_v(g, i, j, k)];
    const vm_float_t x0 = (mac_v_at(v, solid, g, i - 1, j, k) - vc) * inv_x2;
    const vm_float_t x1 = (mac_v_at(v, solid, g, i + 1, j, k) - vc) * inv_x2;
    const vm_float_t y0 = (mac_v_at(v, solid, g, i, j - 1, k) - vc) * inv_y2;
    const vm_float_t y1 = (mac_v_at(v, solid, g, i, j + 1, k) - vc) * inv_y2;
    vm_float_t lap = (x0 + x1) + (y0 + y1);

    if (mac_dim3(g)) {
        const vm_float_t inv_z2 = (VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz);
        const vm_float_t z0 = (mac_v_at(v, solid, g, i, j, k - 1) - vc) * inv_z2;
        const vm_float_t z1 = (mac_v_at(v, solid, g, i, j, k + 1) - vc) * inv_z2;
        lap = lap + (z0 + z1);
    }

    return lap;
}

static vm_float_t mac_lap_w(const vm_float_t *w, const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_x2 = (VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx);
    const vm_float_t inv_y2 = (VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy);
    const vm_float_t inv_z2 = (VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz);

    const vm_float_t wc = w[vm_mac_w(g, i, j, k)];
    const vm_float_t x0 = (mac_w_at(w, solid, g, i - 1, j, k) - wc) * inv_x2;
    const vm_float_t x1 = (mac_w_at(w, solid, g, i + 1, j, k) - wc) * inv_x2;
    const vm_float_t y0 = (mac_w_at(w, solid, g, i, j - 1, k) - wc) * inv_y2;
    const vm_float_t y1 = (mac_w_at(w, solid, g, i, j + 1, k) - wc) * inv_y2;
    const vm_float_t z0 = (mac_w_at(w, solid, g, i, j, k - 1) - wc) * inv_z2;
    const vm_float_t z1 = (mac_w_at(w, solid, g, i, j, k + 1) - wc) * inv_z2;

    return ((x0 + x1) + (y0 + y1)) + (z0 + z1);
}

static vm_float_t mac_avg4(const vm_float_t a, const vm_float_t b,
                                  const vm_float_t c, const vm_float_t d)
{
    return ((a + b) + (c + d)) * VM_F(0.25);
}

static vm_float_t mac_upwind(const vm_float_t speed, const vm_float_t inv_h,
                                    const vm_float_t center, const vm_float_t back,
                                    const vm_float_t fwd)
{
    if (speed > VM_F(0.0)) {
        return speed * ((center - back) * inv_h);
    }

    if (speed < VM_F(0.0)) {
        return speed * ((fwd - center) * inv_h);
    }

    return VM_F(0.0);
}

static vm_float_t mac_adv_u(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                                   const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_dx = VM_F(1.0) / g.dx;
    const vm_float_t inv_dy = VM_F(1.0) / g.dy;
    const vm_float_t uc = u[vm_mac_u(g, i, j, k)];
    const vm_float_t uw = mac_u_at(u, solid, g, i - 1, j, k);
    const vm_float_t ue = mac_u_at(u, solid, g, i + 1, j, k);
    const vm_float_t us = mac_u_at(u, solid, g, i, j - 1, k);
    const vm_float_t un = mac_u_at(u, solid, g, i, j + 1, k);
    const vm_float_t v_avg = mac_avg4(
        mac_v_at(v, solid, g, i - 1, j, k),
        mac_v_at(v, solid, g, i, j, k),
        mac_v_at(v, solid, g, i - 1, j + 1, k),
        mac_v_at(v, solid, g, i, j + 1, k));

    const vm_float_t tx = mac_upwind(uc, inv_dx, uc, uw, ue);
    const vm_float_t ty = mac_upwind(v_avg, inv_dy, uc, us, un);
    if (!mac_dim3(g)) {
        return tx + ty;
    }

    const vm_float_t inv_dz = VM_F(1.0) / g.dz;
    const vm_float_t ub = mac_u_at(u, solid, g, i, j, k - 1);
    const vm_float_t ut = mac_u_at(u, solid, g, i, j, k + 1);
    const vm_float_t w_avg = mac_avg4(
        mac_w_at(w, solid, g, i - 1, j, k),
        mac_w_at(w, solid, g, i, j, k),
        mac_w_at(w, solid, g, i - 1, j, k + 1),
        mac_w_at(w, solid, g, i, j, k + 1));

    const vm_float_t tz = mac_upwind(w_avg, inv_dz, uc, ub, ut);
    return (tx + ty) + tz;
}

static vm_float_t mac_adv_v(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                                   const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_dx = VM_F(1.0) / g.dx;
    const vm_float_t inv_dy = VM_F(1.0) / g.dy;
    const vm_float_t vc = v[vm_mac_v(g, i, j, k)];
    const vm_float_t vw = mac_v_at(v, solid, g, i - 1, j, k);
    const vm_float_t ve = mac_v_at(v, solid, g, i + 1, j, k);
    const vm_float_t vs = mac_v_at(v, solid, g, i, j - 1, k);
    const vm_float_t vn = mac_v_at(v, solid, g, i, j + 1, k);
    const vm_float_t u_avg = mac_avg4(
        mac_u_at(u, solid, g, i, j - 1, k),
        mac_u_at(u, solid, g, i + 1, j - 1, k),
        mac_u_at(u, solid, g, i, j, k),
        mac_u_at(u, solid, g, i + 1, j, k));

    const vm_float_t tx = mac_upwind(u_avg, inv_dx, vc, vw, ve);
    const vm_float_t ty = mac_upwind(vc, inv_dy, vc, vs, vn);
    if (!mac_dim3(g)) {
        return tx + ty;
    }

    const vm_float_t inv_dz = VM_F(1.0) / g.dz;
    const vm_float_t vb = mac_v_at(v, solid, g, i, j, k - 1);
    const vm_float_t vt = mac_v_at(v, solid, g, i, j, k + 1);
    const vm_float_t w_avg = mac_avg4(
        mac_w_at(w, solid, g, i, j - 1, k),
        mac_w_at(w, solid, g, i, j, k),
        mac_w_at(w, solid, g, i, j - 1, k + 1),
        mac_w_at(w, solid, g, i, j, k + 1));

    const vm_float_t tz = mac_upwind(w_avg, inv_dz, vc, vb, vt);
    return (tx + ty) + tz;
}

static vm_float_t mac_adv_w(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                                   const uint8_t *solid, const vm_grid3 g,
                                   const int i, const int j, const int k)
{
    const vm_float_t inv_dx = VM_F(1.0) / g.dx;
    const vm_float_t inv_dy = VM_F(1.0) / g.dy;
    const vm_float_t inv_dz = VM_F(1.0) / g.dz;

    const vm_float_t wc = w[vm_mac_w(g, i, j, k)];
    const vm_float_t ww = mac_w_at(w, solid, g, i - 1, j, k);
    const vm_float_t we = mac_w_at(w, solid, g, i + 1, j, k);
    const vm_float_t ws = mac_w_at(w, solid, g, i, j - 1, k);
    const vm_float_t wn = mac_w_at(w, solid, g, i, j + 1, k);
    const vm_float_t wb = mac_w_at(w, solid, g, i, j, k - 1);
    const vm_float_t wt = mac_w_at(w, solid, g, i, j, k + 1);

    const vm_float_t u_avg = mac_avg4(
        mac_u_at(u, solid, g, i, j, k - 1),
        mac_u_at(u, solid, g, i + 1, j, k - 1),
        mac_u_at(u, solid, g, i, j, k),
        mac_u_at(u, solid, g, i + 1, j, k));

    const vm_float_t v_avg = mac_avg4(
        mac_v_at(v, solid, g, i, j, k - 1),
        mac_v_at(v, solid, g, i, j + 1, k - 1),
        mac_v_at(v, solid, g, i, j, k),
        mac_v_at(v, solid, g, i, j + 1, k));

    const vm_float_t tx = mac_upwind(u_avg, inv_dx, wc, ww, we);
    const vm_float_t ty = mac_upwind(v_avg, inv_dy, wc, ws, wn);
    const vm_float_t tz = mac_upwind(wc, inv_dz, wc, wb, wt);
    return (tx + ty) + tz;
}


#define MAC_SENTINEL VM_F(-12345.0)

static bool same_bits(const vm_float_t a, const vm_float_t b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

typedef struct mac_buf {
    vm_grid3 g;
    int dim3;
    int nu, nv, nw, nc;
    vm_float_t *u;
    vm_float_t *v;
    vm_float_t *w;
} mac_buf;

static mac_buf mac_new(const int nx, const int ny, const int nz, const vm_float_t h)
{
    mac_buf b = {0};
    b.g = vm_grid3_make(nx, ny, nz, h, h, h);
    b.dim3 = nz > 1;
    b.nu = vm_mac_nu(b.g);
    b.nv = vm_mac_nv(b.g);
    b.nw = vm_mac_nw(b.g);
    b.nc = vm_grid_ncells(b.g);
    b.u = (vm_float_t *)calloc((size_t)b.nu, sizeof(vm_float_t));
    b.v = (vm_float_t *)calloc((size_t)b.nv, sizeof(vm_float_t));
    b.w = b.dim3 ? (vm_float_t *)calloc((size_t)b.nw, sizeof(vm_float_t)) : NULL;
    return b;
}

static void mac_release(mac_buf *b)
{
    free(b->u);
    free(b->v);
    free(b->w);
    b->u = NULL;
    b->v = NULL;
    b->w = NULL;
}

static void mac_require(const mac_buf *b)
{
    REQUIRE(b->u && b->v);
    if (b->dim3) {
        REQUIRE(b->w);
    }
}

static void fill_n(vm_float_t *p, const int n, const vm_float_t v)
{
    for (int i = 0; i < n; ++i) {
        p[i] = v;
    }
}

static vm_float_t *alloc_fill(const int n, const vm_float_t v)
{
    vm_float_t *p = (vm_float_t *)malloc((size_t)n * sizeof(vm_float_t));
    if (p) {
        fill_n(p, n, v);
    }
    return p;
}

static int u_full(const vm_grid3 g, const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (i <= 0 || i >= g.nx || j <= 0 || j >= g.ny - 1) {
        return 0;
    }
    if (nz > 1 && (k <= 0 || k >= nz - 1)) {
        return 0;
    }
    return 1;
}

static int v_full(const vm_grid3 g, const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (j <= 0 || j >= g.ny || i <= 0 || i >= g.nx - 1) {
        return 0;
    }
    if (nz > 1 && (k <= 0 || k >= nz - 1)) {
        return 0;
    }
    return 1;
}

static int w_full(const vm_grid3 g, const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (k <= 0 || k >= nz || i <= 0 || i >= g.nx - 1 || j <= 0 || j >= g.ny - 1) {
        return 0;
    }
    return 1;
}

static void require_boundaries(const mac_buf *b, const vm_float_t *au, const vm_float_t *av,
                               const vm_float_t *aw)
{
    const int nz = mac_nz(b->g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            REQUIRE(same_bits(au[vm_mac_u(b->g, 0, j, k)], MAC_SENTINEL));
            REQUIRE(same_bits(au[vm_mac_u(b->g, b->g.nx, j, k)], MAC_SENTINEL));
        }
        for (int i = 0; i < b->g.nx; ++i) {
            REQUIRE(same_bits(av[vm_mac_v(b->g, i, 0, k)], MAC_SENTINEL));
            REQUIRE(same_bits(av[vm_mac_v(b->g, i, b->g.ny, k)], MAC_SENTINEL));
        }
    }
    if (!b->dim3) {
        return;
    }
    for (int j = 0; j < b->g.ny; ++j) {
        for (int i = 0; i < b->g.nx; ++i) {
            REQUIRE(same_bits(aw[vm_mac_w(b->g, i, j, 0)], MAC_SENTINEL));
            REQUIRE(same_bits(aw[vm_mac_w(b->g, i, j, nz)], MAC_SENTINEL));
        }
    }
}

TEST_CASE(vm_mac_face_counts_reject_overflow, "[mac]") {
    const vm_grid3 wide_u = vm_grid3_make(1, 2000000000, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_grid_ncells(wide_u) == 2000000000);
    REQUIRE(vm_mac_nu(wide_u) == 0);

    const vm_grid3 wide_v = vm_grid3_make(2000000000, 1, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_grid_ncells(wide_v) == 2000000000);
    REQUIRE(vm_mac_nv(wide_v) == 0);

    const vm_grid3 wide_w = vm_grid3_make(1000, 1000, 2147, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_grid_ncells(wide_w) == 2147000000);
    REQUIRE(vm_mac_nw(wide_w) == 0);

    const vm_grid3 max_x = vm_grid3_make(VECMAT_INT_MAX, 1, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_grid_ncells(max_x) == VECMAT_INT_MAX);
    REQUIRE(vm_mac_nu(max_x) == 0);

    const vm_grid3 ok2 = vm_grid3_make(8, 8, 1, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_mac_nu(ok2) == 72);
    REQUIRE(vm_mac_nv(ok2) == 72);
    REQUIRE(vm_mac_nw(ok2) == 0);

    const vm_grid3 ok3 = vm_grid3_make(8, 8, 8, VM_F(1.0), VM_F(1.0), VM_F(1.0));
    REQUIRE(vm_mac_nu(ok3) == 576);
    REQUIRE(vm_mac_nv(ok3) == 576);
    REQUIRE(vm_mac_nw(ok3) == 576);
}

TEST_CASE(mac_curl_2d_matches_curl_z, "[mac]") {
    for (int t = 0; t < 2; ++t) {
        const vm_float_t hs[2] = { VM_F(1.0), VM_F(0.5) };
        mac_buf b = mac_new(6, 5, 1, hs[t]);
        mac_require(&b);
        for (int j = 0; j <= b.g.ny; ++j) {
            for (int i = 0; i < b.g.nx; ++i) {
                b.v[vm_mac_v(b.g, i, j, 0)] = ((vm_float_t)i + VM_F(0.5)) * b.g.dx;
            }
        }
        for (int j = 0; j < b.g.ny; ++j) {
            for (int i = 0; i <= b.g.nx; ++i) {
                b.u[vm_mac_u(b.g, i, j, 0)] = (vm_float_t)j * b.g.dy;
            }
        }
        vm_float_t *cz = (vm_float_t *)calloc((size_t)b.nc, sizeof(vm_float_t));
        vm_float_t *ref = (vm_float_t *)calloc((size_t)b.nc, sizeof(vm_float_t));
        vm_float_t *cx = alloc_fill(b.nc, MAC_SENTINEL);
        vm_float_t *cy = alloc_fill(b.nc, MAC_SENTINEL);
        REQUIRE(cz && ref && cx && cy);
        vm_mac_curl_z(ref, b.u, b.v, b.g);
        vm_mac_curl(cx, cy, cz, b.u, b.v, NULL, b.g);
        for (int n = 0; n < b.nc; ++n) {
            REQUIRE(same_bits(cz[n], ref[n]));
            REQUIRE(same_bits(cx[n], MAC_SENTINEL));
            REQUIRE(same_bits(cy[n], MAC_SENTINEL));
        }
        for (int j = 0; j < b.g.ny; ++j) {
            for (int i = 0; i < b.g.nx; ++i) {
                const vm_float_t expect = (i > 0 && i < b.g.nx - 1) ? VM_F(2.0) : VM_F(1.0);
                /* u = y contributes the same wide difference, with the opposite sign. */
                const vm_float_t from_u = (j > 0 && j < b.g.ny - 1) ? VM_F(2.0) : VM_F(1.0);
                REQUIRE(same_bits(cz[vm_grid_cell(b.g, i, j, 0)], expect - from_u));
            }
        }
        vm_grid3 flat = b.g;
        flat.nz = 0;
        vm_float_t *cz0 = alloc_fill(b.nc, MAC_SENTINEL);
        REQUIRE(cz0);
        vm_mac_curl(NULL, NULL, cz0, b.u, b.v, NULL, flat);
        for (int n = 0; n < b.nc; ++n) {
            REQUIRE(same_bits(cz0[n], ref[n]));
        }
        free(cz);
        free(ref);
        free(cx);
        free(cy);
        free(cz0);
        mac_release(&b);
    }
}

TEST_CASE(mac_curl_3d_matches_flat_z, "[mac]") {
    mac_buf d2 = mac_new(5, 4, 1, VM_F(1.0));
    mac_buf d3 = mac_new(5, 4, 3, VM_F(1.0));
    mac_require(&d2);
    mac_require(&d3);
    for (int j = 0; j < d2.g.ny; ++j) {
        for (int i = 0; i <= d2.g.nx; ++i) {
            d2.u[vm_mac_u(d2.g, i, j, 0)] = VM_F(0.25) * (vm_float_t)(i + 3 * j);
        }
    }
    for (int j = 0; j <= d2.g.ny; ++j) {
        for (int i = 0; i < d2.g.nx; ++i) {
            d2.v[vm_mac_v(d2.g, i, j, 0)] = VM_F(0.5) * (vm_float_t)(j - 2 * i);
        }
    }
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < d3.g.ny; ++j) {
            for (int i = 0; i <= d3.g.nx; ++i) {
                d3.u[vm_mac_u(d3.g, i, j, k)] = d2.u[vm_mac_u(d2.g, i, j, 0)];
            }
        }
        for (int j = 0; j <= d3.g.ny; ++j) {
            for (int i = 0; i < d3.g.nx; ++i) {
                d3.v[vm_mac_v(d3.g, i, j, k)] = d2.v[vm_mac_v(d2.g, i, j, 0)];
            }
        }
    }
    vm_float_t *cz2 = (vm_float_t *)calloc((size_t)d2.nc, sizeof(vm_float_t));
    vm_float_t *cx = (vm_float_t *)calloc((size_t)d3.nc, sizeof(vm_float_t));
    vm_float_t *cy = (vm_float_t *)calloc((size_t)d3.nc, sizeof(vm_float_t));
    vm_float_t *cz3 = (vm_float_t *)calloc((size_t)d3.nc, sizeof(vm_float_t));
    vm_float_t *ref = (vm_float_t *)calloc((size_t)d3.nc, sizeof(vm_float_t));
    REQUIRE(cz2 && cx && cy && cz3 && ref);
    vm_mac_curl(NULL, NULL, cz2, d2.u, d2.v, NULL, d2.g);
    vm_mac_curl_z(ref, d3.u, d3.v, d3.g);
    vm_mac_curl(cx, cy, cz3, d3.u, d3.v, d3.w, d3.g);
    for (int n = 0; n < d3.nc; ++n) {
        REQUIRE(same_bits(cz3[n], ref[n]));
        REQUIRE(same_bits(cx[n], VM_F(0.0)));
        REQUIRE(same_bits(cy[n], VM_F(0.0)));
    }
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < d3.g.ny; ++j) {
            for (int i = 0; i < d3.g.nx; ++i) {
                REQUIRE(same_bits(cz3[vm_grid_cell(d3.g, i, j, k)],
                                  cz2[vm_grid_cell(d2.g, i, j, 0)]));
            }
        }
    }
    free(cz2);
    free(cx);
    free(cy);
    free(cz3);
    free(ref);
    mac_release(&d2);
    mac_release(&d3);
}

TEST_CASE(mac_curl_xy_wide_difference, "[mac]") {
    mac_buf b = mac_new(6, 5, 4, VM_F(1.0));
    mac_require(&b);
    const int nz = mac_nz(b.g);
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < b.g.ny; ++j) {
            for (int i = 0; i < b.g.nx; ++i) {
                b.w[vm_mac_w(b.g, i, j, k)] = ((vm_float_t)j + VM_F(0.5)) * b.g.dy;
            }
        }
    }
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b.g.ny; ++j) {
            for (int i = 0; i <= b.g.nx; ++i) {
                b.u[vm_mac_u(b.g, i, j, k)] = ((vm_float_t)k + VM_F(0.5)) * b.g.dz;
            }
        }
    }
    vm_float_t *cx = (vm_float_t *)calloc((size_t)b.nc, sizeof(vm_float_t));
    vm_float_t *cy = (vm_float_t *)calloc((size_t)b.nc, sizeof(vm_float_t));
    vm_float_t *cz = (vm_float_t *)calloc((size_t)b.nc, sizeof(vm_float_t));
    REQUIRE(cx && cy && cz);
    vm_mac_curl(cx, cy, cz, b.u, b.v, b.w, b.g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b.g.ny; ++j) {
            for (int i = 0; i < b.g.nx; ++i) {
                const int c = vm_grid_cell(b.g, i, j, k);
                const vm_float_t cx_expect = (j > 0 && j < b.g.ny - 1) ? VM_F(2.0) : VM_F(1.0);
                const vm_float_t cy_expect = (k > 0 && k < nz - 1) ? VM_F(2.0) : VM_F(1.0);
                REQUIRE(same_bits(cx[c], cx_expect));
                REQUIRE(same_bits(cy[c], cy_expect));
                REQUIRE(same_bits(cz[c], VM_F(0.0)));
            }
        }
    }
    free(cx);
    free(cy);
    free(cz);
    mac_release(&b);
}

TEST_CASE(mac_curl_bad_input_writes_nothing, "[mac]") {
    mac_buf b = mac_new(4, 3, 2, VM_F(1.0));
    mac_require(&b);
    fill_n(b.u, b.nu, VM_F(1.0));
    vm_float_t *cx = alloc_fill(b.nc, MAC_SENTINEL);
    vm_float_t *cy = alloc_fill(b.nc, MAC_SENTINEL);
    vm_float_t *cz = alloc_fill(b.nc, MAC_SENTINEL);
    REQUIRE(cx && cy && cz);
    vm_mac_curl(NULL, cy, cz, b.u, b.v, b.w, b.g);
    vm_mac_curl(cx, cy, cz, NULL, b.v, b.w, b.g);
    vm_mac_curl(cx, cy, cz, b.u, b.v, NULL, b.g);
    vm_grid3 bad = b.g;
    bad.nx = 0;
    vm_mac_curl(cx, cy, cz, b.u, b.v, b.w, bad);
    for (int n = 0; n < b.nc; ++n) {
        REQUIRE(same_bits(cx[n], MAC_SENTINEL));
        REQUIRE(same_bits(cy[n], MAC_SENTINEL));
        REQUIRE(same_bits(cz[n], MAC_SENTINEL));
    }
    free(cx);
    free(cy);
    free(cz);
    mac_release(&b);
}

TEST_CASE(mac_sample_2d_face_and_bilinear, "[mac]") {
    mac_buf b = mac_new(4, 4, 1, VM_F(1.0));
    mac_require(&b);
    for (int j = 0; j < b.g.ny; ++j) {
        for (int i = 0; i <= b.g.nx; ++i) {
            b.u[vm_mac_u(b.g, i, j, 0)] = VM_F(10.0) * (vm_float_t)i + (vm_float_t)j;
        }
    }
    for (int j = 0; j <= b.g.ny; ++j) {
        for (int i = 0; i < b.g.nx; ++i) {
            b.v[vm_mac_v(b.g, i, j, 0)] = (vm_float_t)i + VM_F(100.0) * (vm_float_t)j;
        }
    }
    vm_float_t vel[3] = { MAC_SENTINEL, MAC_SENTINEL, MAC_SENTINEL };
    REQUIRE(vm_mac_sample(vel, b.u, b.v, NULL, b.g, VM_F(2.0), VM_F(1.5), VM_F(99.0)));
    REQUIRE(same_bits(vel[0], b.u[vm_mac_u(b.g, 2, 1, 0)]));
    REQUIRE(same_bits(vel[2], MAC_SENTINEL));

    REQUIRE(vm_mac_sample(vel, b.u, b.v, NULL, b.g, VM_F(1.5), VM_F(1.5), VM_F(0.0)));
    REQUIRE(same_bits(vel[0], VM_F(16.0)));
    REQUIRE(same_bits(vel[1], VM_F(151.0)));

    REQUIRE(vm_mac_sample(vel, b.u, b.v, NULL, b.g, VM_F(0.0), VM_F(0.0), VM_F(0.0)));
    REQUIRE(same_bits(vel[0], b.u[vm_mac_u(b.g, 0, 0, 0)]));
    REQUIRE(same_bits(vel[1], b.v[vm_mac_v(b.g, 0, 0, 0)]));

    mac_buf s = mac_new(4, 4, 1, VM_F(0.5));
    mac_require(&s);
    s.u[vm_mac_u(s.g, 2, 1, 0)] = VM_F(7.0);
    vel[0] = MAC_SENTINEL;
    REQUIRE(vm_mac_sample(vel, s.u, s.v, NULL, s.g, VM_F(1.0), VM_F(0.75), VM_F(0.0)));
    REQUIRE(same_bits(vel[0], VM_F(7.0)));
    mac_release(&b);
    mac_release(&s);
}

TEST_CASE(mac_sample_3d_face_and_trilinear, "[mac]") {
    mac_buf b = mac_new(4, 4, 3, VM_F(1.0));
    mac_require(&b);
    b.u[vm_mac_u(b.g, 2, 1, 1)] = VM_F(42.0);
    for (int k = 0; k <= 3; ++k) {
        b.w[vm_mac_w(b.g, 1, 1, k)] = (vm_float_t)k;
    }
    vm_float_t vel[3] = { MAC_SENTINEL, MAC_SENTINEL, MAC_SENTINEL };
    REQUIRE(vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(2.0), VM_F(1.5), VM_F(1.5)));
    REQUIRE(same_bits(vel[0], VM_F(42.0)));

    REQUIRE(vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(1.5), VM_F(1.5), VM_F(1.5)));
    REQUIRE(same_bits(vel[2], VM_F(1.5)));

    const vm_float_t x1 = (vm_float_t)b.g.nx * b.g.dx;
    const vm_float_t y1 = (vm_float_t)b.g.ny * b.g.dy;
    const vm_float_t z1 = (vm_float_t)mac_nz(b.g) * b.g.dz;
    REQUIRE(vm_mac_sample(vel, b.u, b.v, b.w, b.g, x1, y1, z1));
    mac_release(&b);
}

TEST_CASE(mac_sample_outside_and_bad, "[mac]") {
    mac_buf b = mac_new(4, 3, 2, VM_F(1.0));
    mac_require(&b);
    fill_n(b.u, b.nu, VM_F(1.0));
    fill_n(b.v, b.nv, VM_F(2.0));
    fill_n(b.w, b.nw, VM_F(3.0));
    vm_float_t vel[3] = { MAC_SENTINEL, MAC_SENTINEL, MAC_SENTINEL };
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(-0.1), VM_F(0.5), VM_F(0.5)));
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(4.1), VM_F(0.5), VM_F(0.5)));
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(0.5), VM_F(-1.0), VM_F(0.5)));
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(0.5), VM_F(0.5), VM_F(-0.1)));
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, VM_F(0.5), VM_F(0.5), VM_F(2.1)));
    REQUIRE(!vm_mac_sample(NULL, b.u, b.v, b.w, b.g, VM_F(0.5), VM_F(0.5), VM_F(0.5)));
    REQUIRE(!vm_mac_sample(vel, NULL, b.v, b.w, b.g, VM_F(0.5), VM_F(0.5), VM_F(0.5)));
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, NULL, b.g, VM_F(0.5), VM_F(0.5), VM_F(0.5)));
    const vm_float_t nan_v = (vm_float_t)nan("");
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, b.g, nan_v, VM_F(0.5), VM_F(0.5)));
    vm_grid3 bad = b.g;
    bad.dx = VM_F(0.0);
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, bad, VM_F(0.5), VM_F(0.5), VM_F(0.5)));
    bad = b.g;
    bad.nx = 0;
    REQUIRE(!vm_mac_sample(vel, b.u, b.v, b.w, bad, VM_F(0.5), VM_F(0.5), VM_F(0.5)));
    for (int c = 0; c < 3; ++c) {
        REQUIRE(same_bits(vel[c], MAC_SENTINEL));
    }
    mac_buf d2 = mac_new(3, 3, 1, VM_F(1.0));
    mac_require(&d2);
    REQUIRE(!vm_mac_sample(vel, d2.u, NULL, NULL, d2.g, VM_F(0.2), VM_F(0.2), VM_F(0.0)));
    REQUIRE(same_bits(vel[0], MAC_SENTINEL));
    mac_release(&b);
    mac_release(&d2);
}

static void check_uniform_laplacian(const mac_buf *b, const vm_float_t *lu, const vm_float_t *lv,
                                    const vm_float_t *lw)
{
    const int nz = mac_nz(b->g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 1; i < b->g.nx; ++i) {
                const vm_float_t got = lu[vm_mac_u(b->g, i, j, k)];
                if (u_full(b->g, i, j, k)) {
                    REQUIRE(same_bits(got, VM_F(0.0)));
                }
            }
        }
        for (int j = 1; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                const vm_float_t got = lv[vm_mac_v(b->g, i, j, k)];
                if (v_full(b->g, i, j, k)) {
                    REQUIRE(same_bits(got, VM_F(0.0)));
                }
            }
        }
    }
    /* Ghost 0 at a domain edge, one axis at a time. */
    const int k_in = b->dim3 ? 1 : 0;
    REQUIRE(same_bits(lu[vm_mac_u(b->g, 2, 0, k_in)], VM_F(-1.0)));
    REQUIRE(same_bits(lv[vm_mac_v(b->g, 0, 2, k_in)], VM_F(-1.0)));
    REQUIRE(same_bits(lv[vm_mac_v(b->g, b->g.nx - 1, 2, k_in)], VM_F(-1.0)));
    if (b->dim3) {
        REQUIRE(same_bits(lu[vm_mac_u(b->g, 2, 2, 0)], VM_F(-1.0)));
        REQUIRE(same_bits(lw[vm_mac_w(b->g, 0, 2, 2)], VM_F(-1.0)));
        REQUIRE(same_bits(lw[vm_mac_w(b->g, b->g.nx - 1, 2, 2)], VM_F(-1.0)));
        for (int k = 1; k < nz; ++k) {
            for (int j = 0; j < b->g.ny; ++j) {
                for (int i = 0; i < b->g.nx; ++i) {
                    if (w_full(b->g, i, j, k)) {
                        REQUIRE(same_bits(lw[vm_mac_w(b->g, i, j, k)], VM_F(0.0)));
                    }
                }
            }
        }
    }
}

TEST_CASE(mac_laplacian_uniform_quadratic_and_row_end, "[mac]") {
    for (int s = 0; s < 6; ++s) {
        const int sizes[][3] = {
            { 5, 6, 1 }, { 16, 6, 1 }, { 19, 6, 1 }, { 5, 6, 4 }, { 16, 6, 4 }, { 19, 6, 4 }
        };
        mac_buf b = mac_new(sizes[s][0], sizes[s][1], sizes[s][2], VM_F(1.0));
        mac_require(&b);
        fill_n(b.u, b.nu, VM_F(1.0));
        fill_n(b.v, b.nv, VM_F(1.0));
        if (b.dim3) {
            fill_n(b.w, b.nw, VM_F(1.0));
        }
        vm_float_t *lu = alloc_fill(b.nu, MAC_SENTINEL);
        vm_float_t *lv = alloc_fill(b.nv, MAC_SENTINEL);
        vm_float_t *lw = b.dim3 ? alloc_fill(b.nw, MAC_SENTINEL) : alloc_fill(1, MAC_SENTINEL);
        REQUIRE(lu && lv && lw);
        REQUIRE(vm_mac_laplacian(lu, lv, b.dim3 ? lw : NULL, b.u, b.v, b.w, NULL, b.g));
        if (!b.dim3) {
            REQUIRE(same_bits(lw[0], MAC_SENTINEL));
        }
        require_boundaries(&b, lu, lv, b.dim3 ? lw : lv);
        check_uniform_laplacian(&b, lu, lv, lw);

        for (int k = 0; k < mac_nz(b.g); ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 0; i <= b.g.nx; ++i) {
                    b.u[vm_mac_u(b.g, i, j, k)] = (vm_float_t)(i * i);
                }
            }
        }
        fill_n(b.v, b.nv, VM_F(0.0));
        if (b.dim3) {
            fill_n(b.w, b.nw, VM_F(0.0));
        }
        REQUIRE(vm_mac_laplacian(lu, lv, b.dim3 ? lw : NULL, b.u, b.v, b.w, NULL, b.g));
        for (int k = 0; k < mac_nz(b.g); ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 1; i < b.g.nx; ++i) {
                    if (u_full(b.g, i, j, k)) {
                        REQUIRE(same_bits(lu[vm_mac_u(b.g, i, j, k)], VM_F(2.0)));
                    }
                }
            }
            for (int j = 1; j < b.g.ny; ++j) {
                for (int i = 0; i < b.g.nx; ++i) {
                    REQUIRE(same_bits(lv[vm_mac_v(b.g, i, j, k)], VM_F(0.0)));
                }
            }
        }

        for (int k = 0; k < mac_nz(b.g); ++k) {
            for (int j = 0; j <= b.g.ny; ++j) {
                for (int i = 0; i < b.g.nx; ++i) {
                    b.v[vm_mac_v(b.g, i, j, k)] = (vm_float_t)(j + 1);
                }
            }
        }
        REQUIRE(vm_mac_laplacian(lu, lv, b.dim3 ? lw : NULL, b.u, b.v, b.w, NULL, b.g));
        const int k_end = b.dim3 ? 1 : 0;
        const vm_float_t end = VM_F(-3.0);
        REQUIRE(same_bits(lv[vm_mac_v(b.g, 0, 2, k_end)], end));
        REQUIRE(same_bits(lv[vm_mac_v(b.g, b.g.nx - 1, 2, k_end)], end));
        REQUIRE(same_bits(lv[vm_mac_v(b.g, 3, 2, k_end)], VM_F(0.0)));

        free(lu);
        free(lv);
        free(lw);
        mac_release(&b);
    }
}

TEST_CASE(mac_laplacian_solid_mask, "[mac]") {
    const int dims[][3] = { { 19, 8, 1 }, { 19, 8, 5 } };
    for (int s = 0; s < 2; ++s) {
        mac_buf b = mac_new(dims[s][0], dims[s][1], dims[s][2], VM_F(1.0));
        mac_require(&b);
        fill_n(b.u, b.nu, VM_F(1.0));
        fill_n(b.v, b.nv, VM_F(1.0));
        if (b.dim3) {
            fill_n(b.w, b.nw, VM_F(1.0));
        }
        uint8_t *solid = (uint8_t *)calloc((size_t)b.nc, 1);
        REQUIRE(solid);
        const int ks = b.dim3 ? 2 : 0;
        solid[vm_grid_cell(b.g, 0, 0, 0)] = 1;
        solid[vm_grid_cell(b.g, 5, 3, ks)] = 2;
        solid[vm_grid_cell(b.g, 17, 2, b.dim3 ? 1 : 0)] = 9;
        vm_float_t *lu = alloc_fill(b.nu, MAC_SENTINEL);
        vm_float_t *lv = alloc_fill(b.nv, MAC_SENTINEL);
        vm_float_t *lw = b.dim3 ? alloc_fill(b.nw, MAC_SENTINEL) : NULL;
        REQUIRE(lu && lv && (!b.dim3 || lw));
        REQUIRE(vm_mac_laplacian(lu, lv, lw, b.u, b.v, b.w, solid, b.g));
        require_boundaries(&b, lu, lv, lw);
        REQUIRE(same_bits(lu[vm_mac_u(b.g, 1, 0, 0)], VM_F(0.0)));
        REQUIRE(same_bits(lv[vm_mac_v(b.g, 0, 1, 0)], VM_F(0.0)));
        REQUIRE(same_bits(lu[vm_mac_u(b.g, 5, 3, ks)], VM_F(0.0)));
        REQUIRE(same_bits(lu[vm_mac_u(b.g, 6, 3, ks)], VM_F(0.0)));
        REQUIRE(same_bits(lv[vm_mac_v(b.g, 5, 3, ks)], VM_F(0.0)));
        REQUIRE(same_bits(lv[vm_mac_v(b.g, 5, 4, ks)], VM_F(0.0)));
        REQUIRE(same_bits(lu[vm_mac_u(b.g, 4, 3, ks)], VM_F(-1.0)));
        if (b.dim3) {
            REQUIRE(same_bits(lw[vm_mac_w(b.g, 5, 3, ks)], VM_F(0.0)));
            REQUIRE(same_bits(lw[vm_mac_w(b.g, 5, 3, ks + 1)], VM_F(0.0)));
        }
        free(lu);
        free(lv);
        free(lw);
        free(solid);
        mac_release(&b);
    }
}

TEST_CASE(mac_laplacian_bad_input, "[mac]") {
    mac_buf b = mac_new(4, 4, 2, VM_F(1.0));
    mac_require(&b);
    vm_float_t *lu = alloc_fill(b.nu, MAC_SENTINEL);
    vm_float_t *lv = alloc_fill(b.nv, MAC_SENTINEL);
    vm_float_t *lw = alloc_fill(b.nw, MAC_SENTINEL);
    REQUIRE(lu && lv && lw);
    REQUIRE(!vm_mac_laplacian(NULL, lv, lw, b.u, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_laplacian(lu, NULL, lw, b.u, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_laplacian(lu, lv, NULL, b.u, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_laplacian(lu, lv, lw, NULL, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_laplacian(lu, lv, lw, b.u, b.v, NULL, NULL, b.g));
    vm_grid3 bad = b.g;
    bad.dx = VM_F(0.0);
    REQUIRE(!vm_mac_laplacian(lu, lv, lw, b.u, b.v, b.w, NULL, bad));
    bad = b.g;
    bad.dz = VM_F(-1.0);
    REQUIRE(!vm_mac_laplacian(lu, lv, lw, b.u, b.v, b.w, NULL, bad));
    bad = b.g;
    bad.ny = 0;
    REQUIRE(!vm_mac_laplacian(lu, lv, lw, b.u, b.v, b.w, NULL, bad));
    for (int i = 0; i < b.nu; ++i) {
        REQUIRE(same_bits(lu[i], MAC_SENTINEL));
    }
    for (int i = 0; i < b.nv; ++i) {
        REQUIRE(same_bits(lv[i], MAC_SENTINEL));
    }
    for (int i = 0; i < b.nw; ++i) {
        REQUIRE(same_bits(lw[i], MAC_SENTINEL));
    }

    mac_buf d2 = mac_new(4, 3, 1, VM_F(1.0));
    mac_require(&d2);
    vm_float_t *a = alloc_fill(d2.nu, MAC_SENTINEL);
    vm_float_t *c = alloc_fill(d2.nv, MAC_SENTINEL);
    vm_float_t extra = MAC_SENTINEL;
    REQUIRE(a && c);
    REQUIRE(vm_mac_laplacian(a, c, &extra, d2.u, d2.v, NULL, NULL, d2.g));
    REQUIRE(same_bits(extra, MAC_SENTINEL));
    mac_buf one = mac_new(1, 1, 1, VM_F(1.0));
    mac_require(&one);
    vm_float_t *ou = alloc_fill(one.nu, MAC_SENTINEL);
    vm_float_t *ov = alloc_fill(one.nv, MAC_SENTINEL);
    REQUIRE(ou && ov);
    REQUIRE(vm_mac_laplacian(ou, ov, NULL, one.u, one.v, NULL, NULL, one.g));
    require_boundaries(&one, ou, ov, NULL);
    free(lu);
    free(lv);
    free(lw);
    free(a);
    free(c);
    free(ou);
    free(ov);
    mac_release(&b);
    mac_release(&d2);
    mac_release(&one);
}

static void check_advect_against_scalar(const mac_buf *b, const uint8_t *solid,
                                        const vm_float_t *au, const vm_float_t *av,
                                        const vm_float_t *aw)
{
    const int nz = mac_nz(b->g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 1; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_u_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_u(b->u, b->v, b->w, solid, b->g, i, j, k);
                REQUIRE(same_bits(au[vm_mac_u(b->g, i, j, k)], expect));
            }
        }
        for (int j = 1; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_v_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_v(b->u, b->v, b->w, solid, b->g, i, j, k);
                REQUIRE(same_bits(av[vm_mac_v(b->g, i, j, k)], expect));
            }
        }
        if (!b->dim3 || k == 0) {
            continue;
        }
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_w_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_w(b->u, b->v, b->w, solid, b->g, i, j, k);
                REQUIRE(same_bits(aw[vm_mac_w(b->g, i, j, k)], expect));
            }
        }
    }
}

TEST_CASE(mac_advect_uniform_and_upwind, "[mac]") {
    const int sizes[][3] = { { 5, 6, 1 }, { 20, 6, 1 }, { 8, 5, 4 }, { 20, 6, 4 } };
    for (int s = 0; s < 4; ++s) {
        mac_buf b = mac_new(sizes[s][0], sizes[s][1], sizes[s][2], VM_F(1.0));
        mac_require(&b);
        const int nz = mac_nz(b.g);
        fill_n(b.u, b.nu, VM_F(1.5));
        fill_n(b.v, b.nv, VM_F(0.5));
        if (b.dim3) {
            fill_n(b.w, b.nw, VM_F(0.25));
        }
        vm_float_t *au = alloc_fill(b.nu, MAC_SENTINEL);
        vm_float_t *av = alloc_fill(b.nv, MAC_SENTINEL);
        vm_float_t *aw = b.dim3 ? alloc_fill(b.nw, MAC_SENTINEL) : NULL;
        REQUIRE(au && av && (!b.dim3 || aw));
        REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
        require_boundaries(&b, au, av, aw);
        for (int k = 0; k < nz; ++k) {
            for (int j = 1; j < b.g.ny; ++j) {
                for (int i = 1; i < b.g.nx; ++i) {
                    if (!b.dim3 || k >= 1) {
                        REQUIRE(same_bits(au[vm_mac_u(b.g, i, j, k)], VM_F(0.0)));
                    }
                }
            }
            for (int j = 1; j < b.g.ny; ++j) {
                for (int i = 1; i < b.g.nx; ++i) {
                    if (!b.dim3 || k >= 1) {
                        REQUIRE(same_bits(av[vm_mac_v(b.g, i, j, k)], VM_F(0.0)));
                    }
                }
            }
        }

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 0; i <= b.g.nx; ++i) {
                    b.u[vm_mac_u(b.g, i, j, k)] = (vm_float_t)i;
                }
            }
        }
        fill_n(b.v, b.nv, VM_F(0.0));
        if (b.dim3) {
            fill_n(b.w, b.nw, VM_F(0.0));
        }
        REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 1; i < b.g.nx; ++i) {
                    REQUIRE(same_bits(au[vm_mac_u(b.g, i, j, k)], (vm_float_t)i));
                }
            }
            for (int j = 1; j < b.g.ny; ++j) {
                for (int i = 0; i < b.g.nx; ++i) {
                    REQUIRE(same_bits(av[vm_mac_v(b.g, i, j, k)], VM_F(0.0)));
                }
            }
        }

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 0; i <= b.g.nx; ++i) {
                    b.u[vm_mac_u(b.g, i, j, k)] = -(vm_float_t)i;
                }
            }
        }
        REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
        REQUIRE(same_bits(au[vm_mac_u(b.g, 3, 1, 0)], VM_F(3.0)));

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 0; i <= b.g.nx; ++i) {
                    b.u[vm_mac_u(b.g, i, j, k)] = (vm_float_t)i - VM_F(8.0);
                }
            }
        }
        REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
        if (b.g.nx > 9) {
            REQUIRE(same_bits(au[vm_mac_u(b.g, 9, 1, 0)], VM_F(1.0)));
            REQUIRE(same_bits(au[vm_mac_u(b.g, 7, 1, 0)], VM_F(-1.0)));
            REQUIRE(same_bits(au[vm_mac_u(b.g, 8, 1, 0)], VM_F(0.0)));
        }

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < b.g.ny; ++j) {
                for (int i = 0; i <= b.g.nx; ++i) {
                    b.u[vm_mac_u(b.g, i, j, k)] = (vm_float_t)(j + 1);
                }
            }
        }
        fill_n(b.v, b.nv, VM_F(1.0));
        REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
        for (int i = 1; i < b.g.nx; ++i) {
            REQUIRE(same_bits(au[vm_mac_u(b.g, i, 0, 0)], VM_F(1.0)));
            REQUIRE(same_bits(au[vm_mac_u(b.g, i, b.g.ny - 1, 0)], VM_F(1.0)));
        }

        if (b.dim3) {
            fill_n(b.u, b.nu, VM_F(0.0));
            fill_n(b.v, b.nv, VM_F(0.0));
            for (int k = 0; k <= nz; ++k) {
                for (int j = 0; j < b.g.ny; ++j) {
                    for (int i = 0; i < b.g.nx; ++i) {
                        b.w[vm_mac_w(b.g, i, j, k)] = (vm_float_t)k;
                    }
                }
            }
            REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, b.g));
            REQUIRE(same_bits(aw[vm_mac_w(b.g, 2, 2, 2)], VM_F(2.0)));
        }
        free(au);
        free(av);
        free(aw);
        mac_release(&b);
    }
}

TEST_CASE(mac_advect_solid_mask, "[mac]") {
    mac_buf b = mac_new(19, 8, 1, VM_F(1.0));
    mac_require(&b);
    for (int j = 0; j < b.g.ny; ++j) {
        for (int i = 0; i <= b.g.nx; ++i) {
            b.u[vm_mac_u(b.g, i, j, 0)] = (vm_float_t)i;
        }
    }
    uint8_t *solid = (uint8_t *)calloc((size_t)b.nc, 1);
    REQUIRE(solid);
    solid[vm_grid_cell(b.g, 5, 3, 0)] = 1;
    vm_float_t *au = alloc_fill(b.nu, MAC_SENTINEL);
    vm_float_t *av = alloc_fill(b.nv, MAC_SENTINEL);
    REQUIRE(au && av);
    REQUIRE(vm_mac_advect(au, av, NULL, b.u, b.v, NULL, solid, b.g));
    require_boundaries(&b, au, av, NULL);
    REQUIRE(same_bits(au[vm_mac_u(b.g, 5, 3, 0)], VM_F(0.0)));
    REQUIRE(same_bits(au[vm_mac_u(b.g, 6, 3, 0)], VM_F(0.0)));
    REQUIRE(same_bits(au[vm_mac_u(b.g, 4, 3, 0)], VM_F(4.0)));
    REQUIRE(same_bits(au[vm_mac_u(b.g, 7, 3, 0)], VM_F(49.0)));
    REQUIRE(same_bits(au[vm_mac_u(b.g, 7, 1, 0)], VM_F(7.0)));
    free(au);
    free(av);
    free(solid);
    mac_release(&b);
}

TEST_CASE(mac_advect_bad_input, "[mac]") {
    mac_buf b = mac_new(4, 3, 2, VM_F(1.0));
    mac_require(&b);
    vm_float_t *au = alloc_fill(b.nu, MAC_SENTINEL);
    vm_float_t *av = alloc_fill(b.nv, MAC_SENTINEL);
    vm_float_t *aw = alloc_fill(b.nw, MAC_SENTINEL);
    REQUIRE(au && av && aw);
    REQUIRE(!vm_mac_advect(NULL, av, aw, b.u, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_advect(au, av, NULL, b.u, b.v, b.w, NULL, b.g));
    REQUIRE(!vm_mac_advect(au, av, aw, b.u, NULL, b.w, NULL, b.g));
    vm_grid3 bad = b.g;
    bad.dy = VM_F(0.0);
    REQUIRE(!vm_mac_advect(au, av, aw, b.u, b.v, b.w, NULL, bad));
    for (int i = 0; i < b.nu; ++i) {
        REQUIRE(same_bits(au[i], MAC_SENTINEL));
    }
    for (int i = 0; i < b.nw; ++i) {
        REQUIRE(same_bits(aw[i], MAC_SENTINEL));
    }
    mac_buf one = mac_new(1, 1, 2, VM_F(1.0));
    mac_require(&one);
    vm_float_t *ou = alloc_fill(one.nu, MAC_SENTINEL);
    vm_float_t *ov = alloc_fill(one.nv, MAC_SENTINEL);
    vm_float_t *ow = alloc_fill(one.nw, MAC_SENTINEL);
    REQUIRE(ou && ov && ow);
    REQUIRE(vm_mac_advect(ou, ov, ow, one.u, one.v, one.w, NULL, one.g));
    require_boundaries(&one, ou, ov, ow);
    free(au);
    free(av);
    free(aw);
    free(ou);
    free(ov);
    free(ow);
    mac_release(&b);
    mac_release(&one);
}

static vm_float_t seed_at(const int i, const int j, const int k, const int comp)
{
    const int n = (i * 7 + j * 5 + k * 3 + comp * 11) % 23 + 3;
    return VM_F(3.0) / (vm_float_t)n - VM_F(0.37);
}

static void fill_seed(mac_buf *b)
{
    const int nz = mac_nz(b->g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 0; i <= b->g.nx; ++i) {
                b->u[vm_mac_u(b->g, i, j, k)] = seed_at(i, j, k, 1);
            }
        }
        for (int j = 0; j <= b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                b->v[vm_mac_v(b->g, i, j, k)] = seed_at(i, j, k, 2);
            }
        }
    }
    if (!b->dim3) {
        return;
    }
    for (int k = 0; k <= nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                b->w[vm_mac_w(b->g, i, j, k)] = seed_at(i, j, k, 3);
            }
        }
    }
}

static void check_laplacian_against_scalar(const mac_buf *b, const uint8_t *solid,
                                           const vm_float_t *lu, const vm_float_t *lv,
                                           const vm_float_t *lw)
{
    const int nz = mac_nz(b->g);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 1; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_u_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_u(b->u, solid, b->g, i, j, k);
                REQUIRE(same_bits(lu[vm_mac_u(b->g, i, j, k)], expect));
            }
        }
        for (int j = 1; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_v_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_v(b->v, solid, b->g, i, j, k);
                REQUIRE(same_bits(lv[vm_mac_v(b->g, i, j, k)], expect));
            }
        }
        if (!b->dim3 || k == 0) {
            continue;
        }
        for (int j = 0; j < b->g.ny; ++j) {
            for (int i = 0; i < b->g.nx; ++i) {
                const vm_float_t expect = mac_w_solid(solid, b->g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_w(b->w, solid, b->g, i, j, k);
                REQUIRE(same_bits(lw[vm_mac_w(b->g, i, j, k)], expect));
            }
        }
    }
}

static void mac_seeded_compare(void)
{
    const int sizes[][3] = { { 4, 3, 1 }, { 9, 5, 1 }, { 19, 7, 1 }, { 5, 4, 3 }, { 9, 5, 4 }, { 19, 6, 4 }, { 33, 6, 4 } };
    for (int s = 0; s < 7; ++s) {
        mac_buf b = mac_new(sizes[s][0], sizes[s][1], sizes[s][2], VM_F(1.0));
        mac_require(&b);
        fill_seed(&b);
        uint8_t *solid = (uint8_t *)calloc((size_t)b.nc, 1);
        REQUIRE(solid);
        if (b.g.nx > 6 && b.g.ny > 4) {
            solid[vm_grid_cell(b.g, 5, 3, b.dim3 ? 1 : 0)] = 4;
            solid[vm_grid_cell(b.g, b.g.nx - 2, 1, 0)] = 1;
        }
        const uint8_t *masks[3] = { NULL, solid, solid };
        uint8_t *zeros = (uint8_t *)calloc((size_t)b.nc, 1);
        REQUIRE(zeros);
        masks[1] = zeros;
        for (int m = 0; m < 3; ++m) {
            vm_float_t *lu = alloc_fill(b.nu, MAC_SENTINEL);
            vm_float_t *lv = alloc_fill(b.nv, MAC_SENTINEL);
            vm_float_t *lw = b.dim3 ? alloc_fill(b.nw, MAC_SENTINEL) : NULL;
            vm_float_t *au = alloc_fill(b.nu, MAC_SENTINEL);
            vm_float_t *av = alloc_fill(b.nv, MAC_SENTINEL);
            vm_float_t *aw = b.dim3 ? alloc_fill(b.nw, MAC_SENTINEL) : NULL;
            REQUIRE(lu && lv && au && av);
            REQUIRE(vm_mac_laplacian(lu, lv, lw, b.u, b.v, b.w, masks[m], b.g));
            REQUIRE(vm_mac_advect(au, av, aw, b.u, b.v, b.w, masks[m], b.g));
            require_boundaries(&b, lu, lv, lw);
            require_boundaries(&b, au, av, aw);
            check_laplacian_against_scalar(&b, masks[m], lu, lv, lw);
            check_advect_against_scalar(&b, masks[m], au, av, aw);
            free(lu);
            free(lv);
            free(lw);
            free(au);
            free(av);
            free(aw);
        }
        free(solid);
        free(zeros);
        mac_release(&b);
    }
}

TEST_CASE(mac_seeded_matches_scalar, "[mac]") {
    mac_seeded_compare();
}

/* Public dispatch takes AVX-512 or SVE when that kernel is compiled and the
 * CPU can run it. SVE stays compile-tested on a host that cannot run it. */
TEST_CASE(mac_avx512_sve_matches_scalar, "[mac]") {
    const vm_cpu_features_t compiled = vm_cpu_compiled_features();
    const int avx512 = (compiled & VM_CPU_AVX512F) != 0 && vm_cpu_has(VM_CPU_AVX512F);
    const int sve = (compiled & VM_CPU_SVE) != 0 && vm_cpu_has(VM_CPU_SVE);
    if (!avx512 && !sve) {
        return;
    }

    mac_seeded_compare();
}
