// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_MAC_H
#define VECMAT_MAC_H

/**
 * @file
 * @brief Staggered MAC grid: indexing, divergence, gradient, curl, sample,
 *        viscous Laplacian, and upwind advection.
 * @ingroup vecmat_extras
 *
 * Face counts and indices, divergence, gradient, and `vm_mac_curl_z` live
 * here with the momentum operators. `nz <= 1` is 2-D:
 * `w`, and the z outputs, are NULL. The same functions take `nz > 1` for
 * 3-D. Caller-owned buffers. No allocation. No time loop.
 *
 * `solid` is a byte per cell, length `vm_grid_ncells(g)`. A nonzero byte is
 * solid. NULL means the grid is all fluid. Solids are stair-steps of cells.
 * Domain-boundary faces are left unchanged. A face that touches a solid
 * cell is written 0. A neighbor that is off the grid or on a solid is 0.
 *
 * Outputs must not overlap the velocity buffers.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Returns the number of u-velocity MAC face values for the grid.
 *
 * @param g Grid definition.
 * @return Number of u-faces `(nx + 1) * ny * nz`, or zero if the grid is
 *         invalid or the product does not fit in `int`.
 */
VEC_API int vm_mac_nu(vm_grid3 g);

/**
 * @brief Returns the number of MAC grid v-velocity components.
 *
 * @param g Grid dimensions and spacing.
 * @return Number of v-velocity samples `nx * (ny + 1) * nz`, or zero if the
 *         grid is invalid or the product does not fit in `int`.
 */
VEC_API int vm_mac_nv(vm_grid3 g);

/**
 * @brief Returns the number of MAC grid faces in the z (vertical) direction.
 *
 * @param g Grid dimensions and spacing.
 * @return Number of vertical MAC faces `nx * ny * (nz + 1)`, or 0 if the
 *         grid is invalid, `nz <= 1`, or the product does not fit in `int`.
 */
VEC_API int vm_mac_nw(vm_grid3 g);

/**
 * @brief Compute linear index of u-velocity on MAC grid.
 *
 * @param g Grid descriptor.
 * @param i Cell index in x.
 * @param j Cell index in y.
 * @param k Cell index in z.
 *
 * @return Linear array index for the u-face value.
 */
VEC_API int vm_mac_u(vm_grid3 g, int i, int j, int k);

/**
 * @brief Computes the linear index for the v-component of a MAC grid velocity.
 *
 * @param g Grid descriptor.
 * @param i Cell index in x.
 * @param j Cell index in y.
 * @param k Cell index in z.
 *
 * @return Linear array index for v at the given staggered location.
 */
VEC_API int vm_mac_v(vm_grid3 g, int i, int j, int k);

/**
 * @brief Compute linear index of MAC grid w-component at cell (i,j,k).
 *
 * @param g Grid descriptor.
 * @param i Cell index in x.
 * @param j Cell index in y.
 * @param k Cell index in z.
 *
 * @return Linear array index for the w velocity component.
 */
VEC_API int vm_mac_w(vm_grid3 g, int i, int j, int k);

/**
 * @brief Cell-centered divergence of a MAC velocity field.
 *
 * `w` can be NULL when `g.nz <= 1`. `div` has length `vm_grid_ncells(g)`.
 *
 * @param div Output cell-centered divergence; length `vm_grid_ncells(g)`.
 * @param u   MAC face-centered x-velocity; length `vm_mac_nu(g)`.
 * @param v   MAC face-centered y-velocity; length `vm_mac_nv(g)`.
 * @param w   MAC face-centered z-velocity, or NULL when `g.nz <= 1`; length `vm_mac_nw(g)`.
 * @param g   Grid dimensions and spacing.
 */
VEC_API void vm_mac_div(vm_float_t *div, const vm_float_t *u, const vm_float_t *v, const vm_float_t *w, vm_grid3 g);

/**
 * @brief MAC face gradient of a cell-centered scalar (pressure).
 *
 * Boundary faces are left at 0. `gw` can be NULL when `g.nz <= 1`.
 *
 * @param gu Output MAC face gradient in x; length `vm_mac_nu(g)`.
 * @param gv Output MAC face gradient in y; length `vm_mac_nv(g)`.
 * @param gw Output MAC face gradient in z, or NULL when `g.nz <= 1`; length `vm_mac_nw(g)`.
 * @param p  Cell-centered scalar field; length `vm_grid_ncells(g)`.
 * @param g  Grid dimensions and spacing.
 */
VEC_API void vm_mac_grad(vm_float_t *gu, vm_float_t *gv, vm_float_t *gw, const vm_float_t *p, vm_grid3 g);

/**
 * @brief Cell-centered z-vorticity `(∂v/∂x − ∂u/∂y)` from MAC `u, v`.
 *
 * @param cz Output cell-centered vorticity; length `vm_grid_ncells(g)`.
 * @param u  MAC face-centered x-velocity.
 * @param v  MAC face-centered y-velocity.
 * @param g  Grid dimensions and spacing.
 */
VEC_API void vm_mac_curl_z(vm_float_t *cz, const vm_float_t *u, const vm_float_t *v, vm_grid3 g);

/**
 * @brief Cell-centered curl of a MAC velocity.
 *
 * `cz` is `∂v/∂x − ∂u/∂y`, the same stencil as `vm_mac_curl_z`.
 * `cx` is `∂w/∂y − ∂v/∂z`. `cy` is `∂u/∂z − ∂w/∂x`.
 * In 2-D, `cx`, `cy`, and `w` are NULL and only `cz` is written.
 * A missing pointer or a non-positive `nx` or `ny` writes nothing.
 *
 * @param cx Output x curl, or NULL in 2-D. Length `vm_grid_ncells(g)`.
 * @param cy Output y curl, or NULL in 2-D. Length `vm_grid_ncells(g)`.
 * @param cz Output z curl. Length `vm_grid_ncells(g)`.
 * @param u  MAC x-velocity. Length `vm_mac_nu(g)`.
 * @param v  MAC y-velocity. Length `vm_mac_nv(g)`.
 * @param w  MAC z-velocity, or NULL in 2-D. Length `vm_mac_nw(g)`.
 * @param g  Grid. `nz <= 1` is 2-D.
 */
VEC_API void vm_mac_curl(vm_float_t *cx, vm_float_t *cy, vm_float_t *cz,
                         const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                         vm_grid3 g);

/**
 * @brief Velocity at a world point, bilinear in 2-D and trilinear in 3-D.
 *
 * The origin is the corner of cell `(0, 0, 0)`. `x`, `y`, `z` use the same
 * units as `dx`, `dy`, `dz`. The sample reads the staggered faces. `vel`
 * has 2 components in 2-D and 3 in 3-D. `z` is read only when `nz > 1`.
 * Outside the grid, or on a bad grid or a null pointer, returns false and
 * writes nothing.
 *
 * @param vel Output velocity. Length 2 in 2-D, 3 in 3-D.
 * @param u   MAC x-velocity.
 * @param v   MAC y-velocity.
 * @param w   MAC z-velocity, or NULL in 2-D.
 * @param g   Grid.
 * @param x   World x.
 * @param y   World y.
 * @param z   World z. Ignored in 2-D.
 *
 * @return false if a pointer is null, the grid is bad, or the point is outside.
 */
VEC_API bool vm_mac_sample(vm_float_t *vel,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           vm_grid3 g, vm_float_t x, vm_float_t y, vm_float_t z);

/**
 * @brief Staggered viscous Laplacian of a MAC velocity.
 *
 * Second differences with `dx`, `dy`, `dz`. Five points when `nz <= 1`,
 * seven otherwise. The caller adds `dt * ν * lu`. A missing neighbor, off
 * the domain or on a solid, contributes 0. Domain-boundary faces are not
 * written. A face that touches a solid cell is written 0.
 *
 * @param lu    Output Laplacian of `u`. Length `vm_mac_nu(g)`.
 * @param lv    Output Laplacian of `v`. Length `vm_mac_nv(g)`.
 * @param lw    Output Laplacian of `w`, or NULL in 2-D.
 * @param u     MAC x-velocity.
 * @param v     MAC y-velocity.
 * @param w     MAC z-velocity, or NULL in 2-D.
 * @param solid Cell mask, or NULL.
 * @param g     Grid.
 *
 * @return false if an output or velocity is null, or the grid is bad.
 *         Nothing is written in that case.
 */
VEC_API bool vm_mac_laplacian(vm_float_t *lu, vm_float_t *lv, vm_float_t *lw,
                              const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                              const uint8_t *solid, vm_grid3 g);

/**
 * @brief First-order upwind `(u·∇)u` on the MAC faces.
 *
 * The face-normal speed is the value on that face. Transverse speeds are
 * the average of the neighboring staggered faces. The caller subtracts
 * `dt * au`. Domain-boundary faces are not written. A face that touches a
 * solid cell is written 0. A missing upwind donor is 0.
 *
 * @param au    Output x advection. Length `vm_mac_nu(g)`.
 * @param av    Output y advection. Length `vm_mac_nv(g)`.
 * @param aw    Output z advection, or NULL in 2-D.
 * @param u     MAC x-velocity.
 * @param v     MAC y-velocity.
 * @param w     MAC z-velocity, or NULL in 2-D.
 * @param solid Cell mask, or NULL.
 * @param g     Grid.
 *
 * @return false if an output or velocity is null, or the grid is bad.
 *         Nothing is written in that case.
 */
VEC_API bool vm_mac_advect(vm_float_t *au, vm_float_t *av, vm_float_t *aw,
                           const vm_float_t *u, const vm_float_t *v, const vm_float_t *w,
                           const uint8_t *solid, vm_grid3 g);

#endif /* VECMAT_MAC_H */
