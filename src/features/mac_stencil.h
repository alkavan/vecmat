// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief Scalar MAC Laplacian and upwind stencils.
 *
 * Shared by the scalar sweeps and the SIMD tails. One association, unfused,
 * so a vector lane matches this reference bit for bit. The including TU
 * turns contraction off before this header.
 */

#ifndef VECMAT_FEATURES_MAC_STENCIL_H
#define VECMAT_FEATURES_MAC_STENCIL_H

#include <vecmat.h>

static inline int mac_nz(const vm_grid3 g)
{
    return (g.nz > 0) ? g.nz : 1;
}

static inline int mac_dim3(const vm_grid3 g)
{
    return g.nz > 1;
}

static inline bool mac_grid_ok(const vm_grid3 g)
{
    if (g.nx <= 0 || g.ny <= 0) {
        return false;
    }

    if (!(g.dx > VM_F(0.0)) || !(g.dy > VM_F(0.0))) {
        return false;
    }

    if (mac_dim3(g) && !(g.dz > VM_F(0.0))) {
        return false;
    }

    return true;
}

static inline bool mac_cell_solid(const uint8_t *solid, const vm_grid3 g,
                                  const int i, const int j, const int k)
{
    const int nz = mac_nz(g);
    if (!solid || i < 0 || j < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= nz) {
        return false;
    }
    return solid[vm_grid_cell(g, i, j, k)] != 0;
}

static inline bool mac_u_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i - 1, j, k) || mac_cell_solid(solid, g, i, j, k);
}

static inline bool mac_v_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i, j - 1, k) || mac_cell_solid(solid, g, i, j, k);
}

static inline bool mac_w_solid(const uint8_t *solid, const vm_grid3 g,
                               const int i, const int j, const int k)
{
    return mac_cell_solid(solid, g, i, j, k - 1) || mac_cell_solid(solid, g, i, j, k);
}

static inline vm_float_t mac_u_at(const vm_float_t *u, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_v_at(const vm_float_t *v, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_w_at(const vm_float_t *w, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_lap_u(const vm_float_t *u, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_lap_v(const vm_float_t *v, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_lap_w(const vm_float_t *w, const uint8_t *solid, const vm_grid3 g,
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

static inline vm_float_t mac_avg4(const vm_float_t a, const vm_float_t b,
                                  const vm_float_t c, const vm_float_t d)
{
    return ((a + b) + (c + d)) * VM_F(0.25);
}

static inline vm_float_t mac_upwind(const vm_float_t speed, const vm_float_t inv_h,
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

static inline vm_float_t mac_adv_u(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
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

static inline vm_float_t mac_adv_v(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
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

static inline vm_float_t mac_adv_w(const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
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

#endif /* VECMAT_FEATURES_MAC_STENCIL_H */
