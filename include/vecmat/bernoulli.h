// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_BERNOULLI_H
#define VECMAT_BERNOULLI_H

/**
 * @file
 * @brief Steady incompressible Bernoulli and continuity primitives.
 * @ingroup vecmat_extras
 *
 * Closed-form relations for textbook cases (Venturi, Pitot, Torricelli,
 * fountain, siphon). Steady, inviscid, constant density, along a streamline.
 * Gravity is a parameter. A domain error returns a quiet NaN.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"

/**
 * @brief Downstream speed `v_2 = A_1 v_1 / A_2`.
 *
 * @param A1 Upstream area.
 * @param v1 Upstream velocity along the streamline. Sign is preserved.
 * @param A2 Downstream area.
 *
 * @return Downstream velocity. Quiet NaN if either area is non-positive.
 */
VEC_API vm_float_t vm_continuity_velocity(vm_float_t A1, vm_float_t v1, vm_float_t A2);

/**
 * @brief Speed from volumetric flow `v = Q / A`.
 *
 * @param Q Volumetric flow rate. Sign is preserved.
 * @param A Cross-sectional area.
 *
 * @return Speed. Quiet NaN if the area is non-positive.
 */
VEC_API vm_float_t vm_flow_speed(vm_float_t Q, vm_float_t A);

/**
 * @brief Area from volumetric flow and speed `A = Q / v`.
 *
 * @param Q Volumetric flow rate.
 * @param v Speed along the streamline.
 *
 * @return Area. Quiet NaN if the speed is non-positive.
 */
VEC_API vm_float_t vm_flow_area(vm_float_t Q, vm_float_t v);

/**
 * @brief Dynamic pressure `(1/2) rho v^2`.
 *
 * @param rho Density.
 * @param v Speed along the streamline.
 *
 * @return Dynamic pressure. Quiet NaN if the density is non-positive.
 */
VEC_API vm_float_t vm_dynamic_pressure(vm_float_t rho, vm_float_t v);

/**
 * @brief Pitot speed `v = sqrt(2 (p_0 - p) / rho)`.
 *
 * @param p0 Stagnation pressure.
 * @param p Static pressure.
 * @param rho Density.
 *
 * @return Speed. Quiet NaN if the density is non-positive or
 *         `p_0 - p <= 0`.
 */
VEC_API vm_float_t vm_pitot_speed(vm_float_t p0, vm_float_t p, vm_float_t rho);

/**
 * @brief Torricelli efflux `v = sqrt(2 g h)`.
 *
 * A siphon, or a free discharge set by an elevation drop, is this call
 * with that drop in place of the depth.
 *
 * @param h Depth, or the elevation drop of a siphon.
 * @param g Gravity.
 *
 * @return Exit speed. Quiet NaN if `h <= 0` or `2 g h <= 0`.
 */
VEC_API vm_float_t vm_torricelli(vm_float_t h, vm_float_t g);

/**
 * @brief Fountain height `h = v_0^2 / (2 g)`.
 *
 * @param v0 Exit speed. The square removes the sign.
 * @param g Gravity.
 *
 * @return Height. Quiet NaN if `g <= 0`.
 */
VEC_API vm_float_t vm_fountain_height(vm_float_t v0, vm_float_t g);

/**
 * @brief Bernoulli pressure at a second station.
 *
 * `p_2 = p_1 + (1/2) rho (v_1^2 - v_2^2) + rho g (z_1 - z_2)`.
 *
 * @param p1 Pressure at the first station.
 * @param rho Density.
 * @param v1 Speed at the first station.
 * @param v2 Speed at the second station.
 * @param z1 Elevation at the first station.
 * @param z2 Elevation at the second station.
 * @param g Gravity. Zero drops the elevation term.
 *
 * @return Pressure at the second station. Quiet NaN if the density is
 *         non-positive.
 */
VEC_API vm_float_t vm_bernoulli_pressure(vm_float_t p1, vm_float_t rho,
                                         vm_float_t v1, vm_float_t v2,
                                         vm_float_t z1, vm_float_t z2,
                                         vm_float_t g);

#endif /* VECMAT_BERNOULLI_H */
