// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#include <vecmat.h>

#if !defined(_MSC_VER)
#pragma STDC FP_CONTRACT OFF
#endif

/* GCC ignores the STDC pragma; keep the scalar reference unfused so it
 * matches the SIMD paths bit for bit (AArch64 has scalar fma). */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "features/mac_stencil.h"

/* The AVX2 and AVX-512 kernels check the plain ISA bit, not the FMA level:
 * their TU is built with -mfma but disables contraction and uses no fma
 * intrinsics, so it emits no FMA instructions. Use the FMA level if that
 * ever changes. */
#if defined(VECMAT_ENABLE_AVX512F)
void vm_mac_laplacian_avx512(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                             const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                             const uint8_t *solid, vm_grid3 g);
void vm_mac_advect_avx512(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                          const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                          const uint8_t *solid, vm_grid3 g);
#endif

#if defined(VECMAT_ENABLE_AVX2)
void vm_mac_laplacian_avx2(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           const uint8_t *solid, vm_grid3 g);
void vm_mac_advect_avx2(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                        const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                        const uint8_t *solid, vm_grid3 g);
#endif

#if defined(VECMAT_ENABLE_SVE) || defined(VECMAT_ENABLE_SVE2)
void vm_mac_laplacian_sve(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                          const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                          const uint8_t *solid, vm_grid3 g);
void vm_mac_advect_sve(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                       const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                       const uint8_t *solid, vm_grid3 g);
#endif

#if defined(VECMAT_ENABLE_NEON)
void vm_mac_laplacian_neon(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           const uint8_t *solid, vm_grid3 g);
void vm_mac_advect_neon(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                        const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                        const uint8_t *solid, vm_grid3 g);
#endif

static void mac_curl_xy(vm_float_t *cx, vm_float_t *cy,
                        const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                        const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const vm_float_t inv_x = VM_F(1.0) / g.dx;
    const vm_float_t inv_y = VM_F(1.0) / g.dy;
    const vm_float_t inv_z = VM_F(1.0) / g.dz;

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            for (int i = 0; i < g.nx; ++i) {
                const int i_right = (i + 1 < g.nx) ? i + 1 : i;
                const int i_left = (i > 0) ? i - 1 : i;
                const int j_up = (j + 1 < g.ny) ? j + 1 : j;
                const int j_down = (j > 0) ? j - 1 : j;
                const int k_up = (k + 1 < nz) ? k + 1 : k;
                const int k_down = (k > 0) ? k - 1 : k;
                const int c = vm_grid_cell(g, i, j, k);

                /* Same wide difference as vm_mac_curl_z, cycled. */
                const vm_float_t dw_dy = VM_F(0.5) * (
                    (w[vm_mac_w(g, i, j_up, k)] - w[vm_mac_w(g, i, j_down, k)]) * inv_y
                    + (w[vm_mac_w(g, i, j_up, k + 1)]
                       - w[vm_mac_w(g, i, j_down, k + 1)]) * inv_y);
                const vm_float_t dv_dz = VM_F(0.5) * (
                    (v[vm_mac_v(g, i, j, k_up)] - v[vm_mac_v(g, i, j, k_down)]) * inv_z
                    + (v[vm_mac_v(g, i, j + 1, k_up)]
                       - v[vm_mac_v(g, i, j + 1, k_down)]) * inv_z);
                cx[c] = dw_dy - dv_dz;

                const vm_float_t du_dz = VM_F(0.5) * (
                    (u[vm_mac_u(g, i, j, k_up)] - u[vm_mac_u(g, i, j, k_down)]) * inv_z
                    + (u[vm_mac_u(g, i + 1, j, k_up)]
                       - u[vm_mac_u(g, i + 1, j, k_down)]) * inv_z);
                const vm_float_t dw_dx = VM_F(0.5) * (
                    (w[vm_mac_w(g, i_right, j, k)] - w[vm_mac_w(g, i_left, j, k)]) * inv_x
                    + (w[vm_mac_w(g, i_right, j, k + 1)]
                       - w[vm_mac_w(g, i_left, j, k + 1)]) * inv_x);
                cy[c] = du_dz - dw_dx;
            }
        }
    }
}

void vm_mac_curl(vm_float_t *cx, vm_float_t *cy, vm_float_t *cz,
                 const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                 const vm_grid3 g)
{
    if (!mac_dim3(g)) {
        vm_mac_curl_z(cz, u, v, g);
        return;
    }

    if (!cx || !cy || !cz || !u || !v || !w || g.nx <= 0 || g.ny <= 0) {
        return;
    }

    vm_mac_curl_z(cz, u, v, g);
    mac_curl_xy(cx, cy, u, v, w, g);
}

typedef struct mac_axis {
    int i0;
    int i1;
    vm_float_t t;
} mac_axis;

static mac_axis mac_axis_clamp(vm_float_t g, const int last)
{
    if (g < VM_F(0.0)) {
        g = VM_F(0.0);
    }

    if (g > (vm_float_t)last) {
        g = (vm_float_t)last;
    }

    int i0 = (int)g;
    if (i0 >= last) {
        const mac_axis a = { .i0 = last, .i1 = last, .t = VM_F(0.0) };
        return a;
    }

    if (i0 < 0) {
        i0 = 0;
    }

    const mac_axis a = { .i0 = i0, .i1 = i0 + 1, .t = g - (vm_float_t)i0 };
    return a;
}

static vm_float_t mac_lerp(const vm_float_t a, const vm_float_t b, const vm_float_t t)
{
    return a + (b - a) * t;
}

static vm_float_t mac_trilerp(const vm_float_t c000, const vm_float_t c100,
                              const vm_float_t c010, const vm_float_t c110,
                              const vm_float_t c001, const vm_float_t c101,
                              const vm_float_t c011, const vm_float_t c111,
                              const vm_float_t tx, const vm_float_t ty, const vm_float_t tz)
{
    const vm_float_t c00 = mac_lerp(c000, c100, tx);
    const vm_float_t c10 = mac_lerp(c010, c110, tx);
    const vm_float_t c01 = mac_lerp(c001, c101, tx);
    const vm_float_t c11 = mac_lerp(c011, c111, tx);
    const vm_float_t c0 = mac_lerp(c00, c10, ty);
    const vm_float_t c1 = mac_lerp(c01, c11, ty);
    return mac_lerp(c0, c1, tz);
}

static vm_float_t mac_sample_u(const vm_float_t *u, const vm_grid3 g,
                               const vm_float_t x, const vm_float_t y, const vm_float_t z)
{
    const int nz = mac_nz(g);
    const mac_axis ax = mac_axis_clamp(x / g.dx, g.nx);
    const mac_axis ay = mac_axis_clamp(y / g.dy - VM_F(0.5), g.ny - 1);
    const mac_axis az = mac_dim3(g)
        ? mac_axis_clamp(z / g.dz - VM_F(0.5), nz - 1)
        : (mac_axis){ .i0 = 0, .i1 = 0, .t = VM_F(0.0) };

    return mac_trilerp(
        u[vm_mac_u(g, ax.i0, ay.i0, az.i0)], u[vm_mac_u(g, ax.i1, ay.i0, az.i0)],
        u[vm_mac_u(g, ax.i0, ay.i1, az.i0)], u[vm_mac_u(g, ax.i1, ay.i1, az.i0)],
        u[vm_mac_u(g, ax.i0, ay.i0, az.i1)], u[vm_mac_u(g, ax.i1, ay.i0, az.i1)],
        u[vm_mac_u(g, ax.i0, ay.i1, az.i1)], u[vm_mac_u(g, ax.i1, ay.i1, az.i1)],
        ax.t, ay.t, az.t);
}

static vm_float_t mac_sample_v(const vm_float_t *v, const vm_grid3 g,
                               const vm_float_t x, const vm_float_t y, const vm_float_t z)
{
    const int nz = mac_nz(g);
    const mac_axis ax = mac_axis_clamp(x / g.dx - VM_F(0.5), g.nx - 1);
    const mac_axis ay = mac_axis_clamp(y / g.dy, g.ny);
    const mac_axis az = mac_dim3(g)
        ? mac_axis_clamp(z / g.dz - VM_F(0.5), nz - 1)
        : (mac_axis){ .i0 = 0, .i1 = 0, .t = VM_F(0.0) };

    return mac_trilerp(
        v[vm_mac_v(g, ax.i0, ay.i0, az.i0)], v[vm_mac_v(g, ax.i1, ay.i0, az.i0)],
        v[vm_mac_v(g, ax.i0, ay.i1, az.i0)], v[vm_mac_v(g, ax.i1, ay.i1, az.i0)],
        v[vm_mac_v(g, ax.i0, ay.i0, az.i1)], v[vm_mac_v(g, ax.i1, ay.i0, az.i1)],
        v[vm_mac_v(g, ax.i0, ay.i1, az.i1)], v[vm_mac_v(g, ax.i1, ay.i1, az.i1)],
        ax.t, ay.t, az.t);
}

static vm_float_t mac_sample_w(const vm_float_t *w, const vm_grid3 g,
                               const vm_float_t x, const vm_float_t y, const vm_float_t z)
{
    const int nz = mac_nz(g);
    const mac_axis ax = mac_axis_clamp(x / g.dx - VM_F(0.5), g.nx - 1);
    const mac_axis ay = mac_axis_clamp(y / g.dy - VM_F(0.5), g.ny - 1);
    const mac_axis az = mac_axis_clamp(z / g.dz, nz);

    return mac_trilerp(
        w[vm_mac_w(g, ax.i0, ay.i0, az.i0)], w[vm_mac_w(g, ax.i1, ay.i0, az.i0)],
        w[vm_mac_w(g, ax.i0, ay.i1, az.i0)], w[vm_mac_w(g, ax.i1, ay.i1, az.i0)],
        w[vm_mac_w(g, ax.i0, ay.i0, az.i1)], w[vm_mac_w(g, ax.i1, ay.i0, az.i1)],
        w[vm_mac_w(g, ax.i0, ay.i1, az.i1)], w[vm_mac_w(g, ax.i1, ay.i1, az.i1)],
        ax.t, ay.t, az.t);
}

static bool mac_inside(const vm_float_t v, const vm_float_t hi)
{
    return v >= VM_F(0.0) && v <= hi;
}

bool vm_mac_sample(vm_float_t *vel,
                   const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                   const vm_grid3 g, const vm_float_t x, const vm_float_t y, const vm_float_t z)
{
    const int dim3 = mac_dim3(g);
    if (!vel || !u || !v || !mac_grid_ok(g) || (dim3 && !w)) {
        return false;
    }

    const int nz = mac_nz(g);
    if (!mac_inside(x, (vm_float_t)g.nx * g.dx) || !mac_inside(y, (vm_float_t)g.ny * g.dy)) {
        return false;
    }

    if (dim3 && !mac_inside(z, (vm_float_t)nz * g.dz)) {
        return false;
    }

    const vm_float_t su = mac_sample_u(u, g, x, y, z);
    const vm_float_t sv = mac_sample_v(v, g, x, y, z);
    const vm_float_t sw = dim3 ? mac_sample_w(w, g, x, y, z) : VM_F(0.0);

    vel[0] = su;
    vel[1] = sv;
    if (dim3) {
        vel[2] = sw;
    }

    return true;
}

static void mac_laplacian_scalar(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                                 const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                                 const uint8_t *solid, const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            for (int i = 1; i < g.nx; ++i) {
                const int idx = vm_mac_u(g, i, j, k);
                lu[idx] = mac_u_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_u(u, solid, g, i, j, k);
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < g.ny; ++j) {
            for (int i = 0; i < g.nx; ++i) {
                const int idx = vm_mac_v(g, i, j, k);
                lv[idx] = mac_v_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_v(v, solid, g, i, j, k);
            }
        }
    }

    if (!dim3) {
        return;
    }

    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            for (int i = 0; i < g.nx; ++i) {
                const int idx = vm_mac_w(g, i, j, k);
                lw[idx] = mac_w_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_lap_w(w, solid, g, i, j, k);
            }
        }
    }
}

bool vm_mac_laplacian(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                      const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                      const uint8_t *solid, const vm_grid3 g)
{
    const int dim3 = mac_dim3(g);
    if (!lu || !lv || !u || !v || !mac_grid_ok(g) || (dim3 && (!lw || !w))) {
        return false;
    }

#if defined(VECMAT_ENABLE_AVX512F)
    if (vm_cpu_has(VM_CPU_AVX512F)) {
        vm_mac_laplacian_avx512(lu, lv, lw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_AVX2)
    if (vm_cpu_has(VM_CPU_AVX2)) {
        vm_mac_laplacian_avx2(lu, lv, lw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_SVE) || defined(VECMAT_ENABLE_SVE2)
    if (vm_cpu_has(VM_LEVEL_SVE)) { /* the SVE2 probe implies SVE */
        vm_mac_laplacian_sve(lu, lv, lw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_NEON)
    if (vm_cpu_has(VM_LEVEL_NEON)) {
        vm_mac_laplacian_neon(lu, lv, lw, u, v, w, solid, g);
        return true;
    }
#endif

    mac_laplacian_scalar(lu, lv, lw, u, v, w, solid, g);
    return true;
}

static void mac_advect_scalar(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                              const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                              const uint8_t *solid, const vm_grid3 g)
{
    const int nz = mac_nz(g);
    const int dim3 = mac_dim3(g);

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            for (int i = 1; i < g.nx; ++i) {
                const int idx = vm_mac_u(g, i, j, k);
                au[idx] = mac_u_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_u(u, v, w, solid, g, i, j, k);
            }
        }
    }

    for (int k = 0; k < nz; ++k) {
        for (int j = 1; j < g.ny; ++j) {
            for (int i = 0; i < g.nx; ++i) {
                const int idx = vm_mac_v(g, i, j, k);
                av[idx] = mac_v_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_v(u, v, w, solid, g, i, j, k);
            }
        }
    }

    if (!dim3) {
        return;
    }

    for (int k = 1; k < nz; ++k) {
        for (int j = 0; j < g.ny; ++j) {
            for (int i = 0; i < g.nx; ++i) {
                const int idx = vm_mac_w(g, i, j, k);
                aw[idx] = mac_w_solid(solid, g, i, j, k)
                    ? VM_F(0.0)
                    : mac_adv_w(u, v, w, solid, g, i, j, k);
            }
        }
    }
}

bool vm_mac_advect(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                   const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                   const uint8_t *solid, const vm_grid3 g)
{
    const int dim3 = mac_dim3(g);
    if (!au || !av || !u || !v || !mac_grid_ok(g) || (dim3 && (!aw || !w))) {
        return false;
    }

#if defined(VECMAT_ENABLE_AVX512F)
    if (vm_cpu_has(VM_CPU_AVX512F)) {
        vm_mac_advect_avx512(au, av, aw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_AVX2)
    if (vm_cpu_has(VM_CPU_AVX2)) {
        vm_mac_advect_avx2(au, av, aw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_SVE) || defined(VECMAT_ENABLE_SVE2)
    if (vm_cpu_has(VM_LEVEL_SVE)) { /* the SVE2 probe implies SVE */
        vm_mac_advect_sve(au, av, aw, u, v, w, solid, g);
        return true;
    }
#endif

#if defined(VECMAT_ENABLE_NEON)
    if (vm_cpu_has(VM_LEVEL_NEON)) {
        vm_mac_advect_neon(au, av, aw, u, v, w, solid, g);
        return true;
    }
#endif

    mac_advect_scalar(au, av, aw, u, v, w, solid, g);
    return true;
}
