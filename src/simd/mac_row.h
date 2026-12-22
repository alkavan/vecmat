// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 * @brief SIMD MAC Laplacian and upwind, one x-row at a time.
 *
 * The including TU defines MAC_LANES, mac_vec, mac_mask, and the macv_*
 * helpers, with contraction off. MAC_LANES is the stack buffer width.
 * MAC_CHUNK is the walk width: the same as MAC_LANES on a fixed ISA, or
 * the runtime vector length on SVE. `i` is the fast index. A full-width
 * window that sits inside a row is one contiguous load. A window that
 * hangs off the row (the x-centered components at the ends) fills those
 * lanes with 0 and does not read the next row. The remainder of a row is
 * the scalar stencil.
 */

#ifndef VECMAT_SIMD_MAC_ROW_H
#define VECMAT_SIMD_MAC_ROW_H

#include "features/mac_stencil.h"

#ifndef MAC_LANES
#error MAC_LANES must be defined
#endif

#ifndef MAC_CHUNK
#define MAC_CHUNK MAC_LANES
#endif

static mac_vec macv_load_row(const vm_float_t *row, const int n, const int i0)
{
    const int lanes = MAC_CHUNK;
    if (i0 >= 0 && i0 + lanes <= n) {
        return macv_load(row + i0);
    }

    vm_float_t tmp[MAC_LANES];
    for (int s = 0; s < lanes; ++s) {
        const int i = i0 + s;
        tmp[s] = (i >= 0 && i < n) ? row[i] : VM_F(0.0);
    }

    return macv_load(tmp);
}

static mac_vec macv_zero_solid_u(const mac_vec v, const uint8_t *solid, const vm_grid3 g,
                                 const int i0, const int j, const int k)
{
    if (!solid) {
        return v;
    }

    uint8_t m[MAC_LANES];
    const int lanes = MAC_CHUNK;
    for (int s = 0; s < lanes; ++s) {
        m[s] = (uint8_t)mac_u_solid(solid, g, i0 + s, j, k);
    }

    return macv_blend(macv_mask_flags(m), macv_zero(), v);
}

static mac_vec macv_zero_solid_v(const mac_vec v, const uint8_t *solid, const vm_grid3 g,
                                 const int i0, const int j, const int k)
{
    if (!solid) {
        return v;
    }

    uint8_t m[MAC_LANES];
    const int lanes = MAC_CHUNK;
    for (int s = 0; s < lanes; ++s) {
        m[s] = (uint8_t)mac_v_solid(solid, g, i0 + s, j, k);
    }

    return macv_blend(macv_mask_flags(m), macv_zero(), v);
}

static mac_vec macv_zero_solid_w(const mac_vec v, const uint8_t *solid, const vm_grid3 g,
                                 const int i0, const int j, const int k)
{
    if (!solid) {
        return v;
    }

    uint8_t m[MAC_LANES];
    const int lanes = MAC_CHUNK;
    for (int s = 0; s < lanes; ++s) {
        m[s] = (uint8_t)mac_w_solid(solid, g, i0 + s, j, k);
    }

    return macv_blend(macv_mask_flags(m), macv_zero(), v);
}

static mac_vec macv_lap(const mac_vec uc, const mac_vec uw, const mac_vec ue,
                        const mac_vec us, const mac_vec un, const mac_vec ub, const mac_vec ut,
                        const mac_vec vx, const mac_vec vy, const mac_vec vz, const int dim3)
{
    const mac_vec x0 = macv_mul(macv_sub(uw, uc), vx);
    const mac_vec x1 = macv_mul(macv_sub(ue, uc), vx);
    const mac_vec y0 = macv_mul(macv_sub(us, uc), vy);
    const mac_vec y1 = macv_mul(macv_sub(un, uc), vy);
    mac_vec lap = macv_add(macv_add(x0, x1), macv_add(y0, y1));

    if (dim3) {
        const mac_vec z0 = macv_mul(macv_sub(ub, uc), vz);
        const mac_vec z1 = macv_mul(macv_sub(ut, uc), vz);
        lap = macv_add(lap, macv_add(z0, z1));
    }

    return lap;
}

static mac_vec macv_upwind(const mac_vec speed, const mac_vec inv, const mac_vec center,
                           const mac_vec back, const mac_vec fwd)
{
    const mac_vec zero = macv_zero();
    const mac_vec pos = macv_mul(speed, macv_mul(macv_sub(center, back), inv));
    const mac_vec neg = macv_mul(speed, macv_mul(macv_sub(fwd, center), inv));
    mac_vec term = macv_blend(macv_cmp_gt(speed, zero), pos, zero);
    term = macv_blend(macv_cmp_lt(speed, zero), neg, term);
    return term;
}

static mac_vec macv_avg4(const mac_vec a, const mac_vec b, const mac_vec c, const mac_vec d)
{
    return macv_mul(macv_add(macv_add(a, b), macv_add(c, d)), macv_set1(VM_F(0.25)));
}

static void mac_row_lap_u(vm_float_t *lu, const vm_float_t *u, const uint8_t *solid,
                            const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);
    const int u_len = g.nx + 1;
    const mac_vec vx = macv_set1((VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx));
    const mac_vec vy = macv_set1((VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy));
    const mac_vec vz = dim3
        ? macv_set1((VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz))
        : macv_zero();
    const mac_vec zero = macv_zero();

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            const vm_float_t *row = u + vm_mac_u(g, 0, j, k);
            vm_float_t *out = lu + vm_mac_u(g, 0, j, k);
            const vm_float_t *south = (j > 0) ? u + vm_mac_u(g, 0, j - 1, k) : NULL;
            const vm_float_t *north = (j + 1 < g.ny) ? u + vm_mac_u(g, 0, j + 1, k) : NULL;
            const vm_float_t *below = (dim3 && k > 0) ? u + vm_mac_u(g, 0, j, k - 1) : NULL;
            const vm_float_t *above = (dim3 && k + 1 < nz) ? u + vm_mac_u(g, 0, j, k + 1) : NULL;

            int i = 1;
            for (; i + MAC_CHUNK <= g.nx; i += MAC_CHUNK) {
                const mac_vec uc = macv_load_row(row, u_len, i);
                const mac_vec uw = macv_zero_solid_u(macv_load_row(row, u_len, i - 1), solid, g, i - 1, j, k);
                const mac_vec ue = macv_zero_solid_u(macv_load_row(row, u_len, i + 1), solid, g, i + 1, j, k);
                const mac_vec us = south
                    ? macv_zero_solid_u(macv_load_row(south, u_len, i), solid, g, i, j - 1, k)
                    : zero;
                const mac_vec un = north
                    ? macv_zero_solid_u(macv_load_row(north, u_len, i), solid, g, i, j + 1, k)
                    : zero;
                const mac_vec ub = below
                    ? macv_zero_solid_u(macv_load_row(below, u_len, i), solid, g, i, j, k - 1)
                    : zero;
                const mac_vec ut = above
                    ? macv_zero_solid_u(macv_load_row(above, u_len, i), solid, g, i, j, k + 1)
                    : zero;
                mac_vec lap = macv_lap(uc, uw, ue, us, un, ub, ut, vx, vy, vz, dim3);
                lap = macv_zero_solid_u(lap, solid, g, i, j, k);
                macv_store(out + i, lap);
            }

            for (; i < g.nx; ++i) {
                out[i] = mac_u_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_u(u, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_lap_v(vm_float_t *lv, const vm_float_t *v, const uint8_t *solid,
                            const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);
    const int n = g.nx;
    const mac_vec vx = macv_set1((VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx));
    const mac_vec vy = macv_set1((VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy));
    const mac_vec vz = dim3
        ? macv_set1((VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz))
        : macv_zero();
    const mac_vec zero = macv_zero();

    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < g.ny; ++j) {
            const vm_float_t *row = v + vm_mac_v(g, 0, j, k);
            vm_float_t *out = lv + vm_mac_v(g, 0, j, k);
            const vm_float_t *south = v + vm_mac_v(g, 0, j - 1, k);
            const vm_float_t *north = v + vm_mac_v(g, 0, j + 1, k);
            const vm_float_t *below = (dim3 && k > 0) ? v + vm_mac_v(g, 0, j, k - 1) : NULL;
            const vm_float_t *above = (dim3 && k + 1 < nz) ? v + vm_mac_v(g, 0, j, k + 1) : NULL;

            int i = 0;
            for (; i + MAC_CHUNK <= n; i += MAC_CHUNK) {
                const mac_vec vc = macv_load_row(row, n, i);
                const mac_vec vw = macv_zero_solid_v(macv_load_row(row, n, i - 1), solid, g, i - 1, j, k);
                const mac_vec ve = macv_zero_solid_v(macv_load_row(row, n, i + 1), solid, g, i + 1, j, k);
                const mac_vec vs = macv_zero_solid_v(macv_load_row(south, n, i), solid, g, i, j - 1, k);
                const mac_vec vn = macv_zero_solid_v(macv_load_row(north, n, i), solid, g, i, j + 1, k);
                const mac_vec vb = below
                    ? macv_zero_solid_v(macv_load_row(below, n, i), solid, g, i, j, k - 1)
                    : zero;
                const mac_vec vt = above
                    ? macv_zero_solid_v(macv_load_row(above, n, i), solid, g, i, j, k + 1)
                    : zero;
                mac_vec lap = macv_lap(vc, vw, ve, vs, vn, vb, vt, vx, vy, vz, dim3);
                lap = macv_zero_solid_v(lap, solid, g, i, j, k);
                macv_store(out + i, lap);
            }

            for (; i < n; ++i) {
                out[i] = mac_v_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_v(v, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_lap_w(vm_float_t *lw, const vm_float_t *w, const uint8_t *solid,
                            const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int n = g.nx;
    const mac_vec vx = macv_set1((VM_F(1.0) / g.dx) * (VM_F(1.0) / g.dx));
    const mac_vec vy = macv_set1((VM_F(1.0) / g.dy) * (VM_F(1.0) / g.dy));
    const mac_vec vz = macv_set1((VM_F(1.0) / g.dz) * (VM_F(1.0) / g.dz));
    const mac_vec zero = macv_zero();

    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            const vm_float_t *row = w + vm_mac_w(g, 0, j, k);
            vm_float_t *out = lw + vm_mac_w(g, 0, j, k);
            const vm_float_t *south = (j > 0) ? w + vm_mac_w(g, 0, j - 1, k) : NULL;
            const vm_float_t *north = (j + 1 < g.ny) ? w + vm_mac_w(g, 0, j + 1, k) : NULL;
            const vm_float_t *below = w + vm_mac_w(g, 0, j, k - 1);
            const vm_float_t *above = w + vm_mac_w(g, 0, j, k + 1);

            int i = 0;
            for (; i + MAC_CHUNK <= n; i += MAC_CHUNK) {
                const mac_vec wc = macv_load_row(row, n, i);
                const mac_vec ww = macv_zero_solid_w(macv_load_row(row, n, i - 1), solid, g, i - 1, j, k);
                const mac_vec we = macv_zero_solid_w(macv_load_row(row, n, i + 1), solid, g, i + 1, j, k);
                const mac_vec ws = south
                    ? macv_zero_solid_w(macv_load_row(south, n, i), solid, g, i, j - 1, k)
                    : zero;
                const mac_vec wn = north
                    ? macv_zero_solid_w(macv_load_row(north, n, i), solid, g, i, j + 1, k)
                    : zero;
                const mac_vec wb = macv_zero_solid_w(macv_load_row(below, n, i), solid, g, i, j, k - 1);
                const mac_vec wt = macv_zero_solid_w(macv_load_row(above, n, i), solid, g, i, j, k + 1);
                mac_vec lap = macv_lap(wc, ww, we, ws, wn, wb, wt, vx, vy, vz, 1);
                lap = macv_zero_solid_w(lap, solid, g, i, j, k);
                macv_store(out + i, lap);
            }

            for (; i < n; ++i) {
                out[i] = mac_w_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_w(w, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_laplacian(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                                const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                                const uint8_t *solid, const vm_grid3 g)
{
    mac_row_lap_u(lu, u, solid, g);
    mac_row_lap_v(lv, v, solid, g);
    if (mac_dim3(g)) {
        mac_row_lap_w(lw, w, solid, g);
    }
}

static void mac_row_adv_u(vm_float_t *au, const vm_float_t *u, const vm_float_t *v,
                            const vm_float_t *w, const uint8_t *solid, const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);
    const int u_len = g.nx + 1;
    const int n = g.nx;
    const mac_vec inv_x = macv_set1(VM_F(1.0) / g.dx);
    const mac_vec inv_y = macv_set1(VM_F(1.0) / g.dy);
    const mac_vec inv_z = dim3 ? macv_set1(VM_F(1.0) / g.dz) : macv_zero();
    const mac_vec zero = macv_zero();

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            const vm_float_t *row = u + vm_mac_u(g, 0, j, k);
            vm_float_t *out = au + vm_mac_u(g, 0, j, k);
            const vm_float_t *south = (j > 0) ? u + vm_mac_u(g, 0, j - 1, k) : NULL;
            const vm_float_t *north = (j + 1 < g.ny) ? u + vm_mac_u(g, 0, j + 1, k) : NULL;
            const vm_float_t *below = (dim3 && k > 0) ? u + vm_mac_u(g, 0, j, k - 1) : NULL;
            const vm_float_t *above = (dim3 && k + 1 < nz) ? u + vm_mac_u(g, 0, j, k + 1) : NULL;
            const vm_float_t *vj = v + vm_mac_v(g, 0, j, k);
            const vm_float_t *vj1 = v + vm_mac_v(g, 0, j + 1, k);
            const vm_float_t *wk = dim3 ? w + vm_mac_w(g, 0, j, k) : NULL;
            const vm_float_t *wk1 = dim3 ? w + vm_mac_w(g, 0, j, k + 1) : NULL;

            int i = 1;
            for (; i + MAC_CHUNK <= g.nx; i += MAC_CHUNK) {
                const mac_vec uc = macv_load_row(row, u_len, i);
                const mac_vec uw = macv_zero_solid_u(macv_load_row(row, u_len, i - 1), solid, g, i - 1, j, k);
                const mac_vec ue = macv_zero_solid_u(macv_load_row(row, u_len, i + 1), solid, g, i + 1, j, k);
                const mac_vec us = south
                    ? macv_zero_solid_u(macv_load_row(south, u_len, i), solid, g, i, j - 1, k)
                    : zero;
                const mac_vec un = north
                    ? macv_zero_solid_u(macv_load_row(north, u_len, i), solid, g, i, j + 1, k)
                    : zero;
                const mac_vec ub = below
                    ? macv_zero_solid_u(macv_load_row(below, u_len, i), solid, g, i, j, k - 1)
                    : zero;
                const mac_vec ut = above
                    ? macv_zero_solid_u(macv_load_row(above, u_len, i), solid, g, i, j, k + 1)
                    : zero;

                const mac_vec v00 = macv_zero_solid_v(macv_load_row(vj, n, i - 1), solid, g, i - 1, j, k);
                const mac_vec v10 = macv_zero_solid_v(macv_load_row(vj, n, i), solid, g, i, j, k);
                const mac_vec v01 = macv_zero_solid_v(macv_load_row(vj1, n, i - 1), solid, g, i - 1, j + 1, k);
                const mac_vec v11 = macv_zero_solid_v(macv_load_row(vj1, n, i), solid, g, i, j + 1, k);
                const mac_vec v_avg = macv_avg4(v00, v10, v01, v11);

                const mac_vec tx = macv_upwind(uc, inv_x, uc, uw, ue);
                const mac_vec ty = macv_upwind(v_avg, inv_y, uc, us, un);
                mac_vec adv = macv_add(tx, ty);

                if (dim3) {
                    const mac_vec w00 = macv_zero_solid_w(macv_load_row(wk, n, i - 1), solid, g, i - 1, j, k);
                    const mac_vec w10 = macv_zero_solid_w(macv_load_row(wk, n, i), solid, g, i, j, k);
                    const mac_vec w01 = macv_zero_solid_w(macv_load_row(wk1, n, i - 1), solid, g, i - 1, j, k + 1);
                    const mac_vec w11 = macv_zero_solid_w(macv_load_row(wk1, n, i), solid, g, i, j, k + 1);
                    const mac_vec w_avg = macv_avg4(w00, w10, w01, w11);
                    const mac_vec tz = macv_upwind(w_avg, inv_z, uc, ub, ut);
                    adv = macv_add(adv, tz);
                }

                adv = macv_zero_solid_u(adv, solid, g, i, j, k);
                macv_store(out + i, adv);
            }

            for (; i < g.nx; ++i) {
                out[i] = mac_u_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_u(u, v, w, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_adv_v(vm_float_t *av, const vm_float_t *u, const vm_float_t *v,
                            const vm_float_t *w, const uint8_t *solid, const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);
    const int u_len = g.nx + 1;
    const int n = g.nx;
    const mac_vec inv_x = macv_set1(VM_F(1.0) / g.dx);
    const mac_vec inv_y = macv_set1(VM_F(1.0) / g.dy);
    const mac_vec inv_z = dim3 ? macv_set1(VM_F(1.0) / g.dz) : macv_zero();
    const mac_vec zero = macv_zero();

    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < g.ny; ++j) {
            const vm_float_t *row = v + vm_mac_v(g, 0, j, k);
            vm_float_t *out = av + vm_mac_v(g, 0, j, k);
            const vm_float_t *south = v + vm_mac_v(g, 0, j - 1, k);
            const vm_float_t *north = v + vm_mac_v(g, 0, j + 1, k);
            const vm_float_t *below = (dim3 && k > 0) ? v + vm_mac_v(g, 0, j, k - 1) : NULL;
            const vm_float_t *above = (dim3 && k + 1 < nz) ? v + vm_mac_v(g, 0, j, k + 1) : NULL;
            const vm_float_t *ujm = u + vm_mac_u(g, 0, j - 1, k);
            const vm_float_t *uj = u + vm_mac_u(g, 0, j, k);
            const vm_float_t *wjm = dim3 ? w + vm_mac_w(g, 0, j - 1, k) : NULL;
            const vm_float_t *wj = dim3 ? w + vm_mac_w(g, 0, j, k) : NULL;
            const vm_float_t *wjm1 = dim3 ? w + vm_mac_w(g, 0, j - 1, k + 1) : NULL;
            const vm_float_t *wj1 = dim3 ? w + vm_mac_w(g, 0, j, k + 1) : NULL;
            int i = 0;
            for (; i + MAC_CHUNK <= n; i += MAC_CHUNK) {
                const mac_vec vc = macv_load_row(row, n, i);
                const mac_vec vw = macv_zero_solid_v(macv_load_row(row, n, i - 1), solid, g, i - 1, j, k);
                const mac_vec ve = macv_zero_solid_v(macv_load_row(row, n, i + 1), solid, g, i + 1, j, k);
                const mac_vec vs = macv_zero_solid_v(macv_load_row(south, n, i), solid, g, i, j - 1, k);
                const mac_vec vn = macv_zero_solid_v(macv_load_row(north, n, i), solid, g, i, j + 1, k);
                const mac_vec vb = below
                    ? macv_zero_solid_v(macv_load_row(below, n, i), solid, g, i, j, k - 1)
                    : zero;
                const mac_vec vt = above
                    ? macv_zero_solid_v(macv_load_row(above, n, i), solid, g, i, j, k + 1)
                    : zero;

                const mac_vec u00 = macv_zero_solid_u(macv_load_row(ujm, u_len, i), solid, g, i, j - 1, k);
                const mac_vec u10 = macv_zero_solid_u(macv_load_row(ujm, u_len, i + 1), solid, g, i + 1, j - 1, k);
                const mac_vec u01 = macv_zero_solid_u(macv_load_row(uj, u_len, i), solid, g, i, j, k);
                const mac_vec u11 = macv_zero_solid_u(macv_load_row(uj, u_len, i + 1), solid, g, i + 1, j, k);
                const mac_vec u_avg = macv_avg4(u00, u10, u01, u11);

                const mac_vec tx = macv_upwind(u_avg, inv_x, vc, vw, ve);
                const mac_vec ty = macv_upwind(vc, inv_y, vc, vs, vn);
                mac_vec adv = macv_add(tx, ty);

                if (dim3) {
                    const mac_vec w00 = macv_zero_solid_w(macv_load_row(wjm, n, i), solid, g, i, j - 1, k);
                    const mac_vec w10 = macv_zero_solid_w(macv_load_row(wj, n, i), solid, g, i, j, k);
                    const mac_vec w01 = macv_zero_solid_w(macv_load_row(wjm1, n, i), solid, g, i, j - 1, k + 1);
                    const mac_vec w11 = macv_zero_solid_w(macv_load_row(wj1, n, i), solid, g, i, j, k + 1);
                    const mac_vec w_avg = macv_avg4(w00, w10, w01, w11);
                    const mac_vec tz = macv_upwind(w_avg, inv_z, vc, vb, vt);
                    adv = macv_add(adv, tz);
                }

                adv = macv_zero_solid_v(adv, solid, g, i, j, k);
                macv_store(out + i, adv);
            }

            for (; i < n; ++i) {
                out[i] = mac_v_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_v(u, v, w, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_adv_w(vm_float_t *aw, const vm_float_t *u, const vm_float_t *v,
                            const vm_float_t *w, const uint8_t *solid, const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int u_len = g.nx + 1;
    const int n = g.nx;
    const mac_vec inv_x = macv_set1(VM_F(1.0) / g.dx);
    const mac_vec inv_y = macv_set1(VM_F(1.0) / g.dy);
    const mac_vec inv_z = macv_set1(VM_F(1.0) / g.dz);
    const mac_vec zero = macv_zero();

    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            const vm_float_t *row = w + vm_mac_w(g, 0, j, k);
            vm_float_t *out = aw + vm_mac_w(g, 0, j, k);
            const vm_float_t *south = (j > 0) ? w + vm_mac_w(g, 0, j - 1, k) : NULL;
            const vm_float_t *north = (j + 1 < g.ny) ? w + vm_mac_w(g, 0, j + 1, k) : NULL;
            const vm_float_t *below = w + vm_mac_w(g, 0, j, k - 1);
            const vm_float_t *above = w + vm_mac_w(g, 0, j, k + 1);
            const vm_float_t *ukm = u + vm_mac_u(g, 0, j, k - 1);
            const vm_float_t *uk = u + vm_mac_u(g, 0, j, k);
            const vm_float_t *vkm = v + vm_mac_v(g, 0, j, k - 1);
            const vm_float_t *vk = v + vm_mac_v(g, 0, j, k);
            const vm_float_t *vkm1 = v + vm_mac_v(g, 0, j + 1, k - 1);
            const vm_float_t *vk1 = v + vm_mac_v(g, 0, j + 1, k);

            int i = 0;
            for (; i + MAC_CHUNK <= n; i += MAC_CHUNK) {
                const mac_vec wc = macv_load_row(row, n, i);
                const mac_vec ww = macv_zero_solid_w(macv_load_row(row, n, i - 1), solid, g, i - 1, j, k);
                const mac_vec we = macv_zero_solid_w(macv_load_row(row, n, i + 1), solid, g, i + 1, j, k);
                const mac_vec ws = south
                    ? macv_zero_solid_w(macv_load_row(south, n, i), solid, g, i, j - 1, k)
                    : zero;
                const mac_vec wn = north
                    ? macv_zero_solid_w(macv_load_row(north, n, i), solid, g, i, j + 1, k)
                    : zero;
                const mac_vec wb = macv_zero_solid_w(macv_load_row(below, n, i), solid, g, i, j, k - 1);
                const mac_vec wt = macv_zero_solid_w(macv_load_row(above, n, i), solid, g, i, j, k + 1);

                const mac_vec u00 = macv_zero_solid_u(macv_load_row(ukm, u_len, i), solid, g, i, j, k - 1);
                const mac_vec u10 = macv_zero_solid_u(macv_load_row(ukm, u_len, i + 1), solid, g, i + 1, j, k - 1);
                const mac_vec u01 = macv_zero_solid_u(macv_load_row(uk, u_len, i), solid, g, i, j, k);
                const mac_vec u11 = macv_zero_solid_u(macv_load_row(uk, u_len, i + 1), solid, g, i + 1, j, k);

                const mac_vec v00 = macv_zero_solid_v(macv_load_row(vkm, n, i), solid, g, i, j, k - 1);
                const mac_vec v10 = macv_zero_solid_v(macv_load_row(vkm1, n, i), solid, g, i, j + 1, k - 1);
                const mac_vec v01 = macv_zero_solid_v(macv_load_row(vk, n, i), solid, g, i, j, k);
                const mac_vec v11 = macv_zero_solid_v(macv_load_row(vk1, n, i), solid, g, i, j + 1, k);

                const mac_vec u_avg = macv_avg4(u00, u10, u01, u11);
                const mac_vec v_avg = macv_avg4(v00, v10, v01, v11);

                const mac_vec tx = macv_upwind(u_avg, inv_x, wc, ww, we);
                const mac_vec ty = macv_upwind(v_avg, inv_y, wc, ws, wn);
                const mac_vec tz = macv_upwind(wc, inv_z, wc, wb, wt);
                mac_vec adv = macv_add(macv_add(tx, ty), tz);
                adv = macv_zero_solid_w(adv, solid, g, i, j, k);
                macv_store(out + i, adv);
            }

            for (; i < n; ++i) {
                out[i] = mac_w_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_w(u, v, w, solid, g, i, j, k);
            }
        }
    }
}

static void mac_row_advect(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                             const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                             const uint8_t *solid, const vm_grid3 g)
{
    mac_row_adv_u(au, u, v, w, solid, g);
    mac_row_adv_v(av, u, v, w, solid, g);
    if (mac_dim3(g)) {
        mac_row_adv_w(aw, u, v, w, solid, g);
    }
}

#endif /* VECMAT_SIMD_MAC_ROW_H */
