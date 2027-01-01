// SPDX-FileCopyrightText: 2025-2026 Igal Alkon
// SPDX-FileCopyrightText: 2026 ALKONTEK <git@alkontek.com>
// SPDX-License-Identifier: BSD-3-Clause

#ifndef VECMAT_STRAIN_H
#define VECMAT_STRAIN_H

/**
 * @file
 * @brief Continuum strain measures, isotropic Hooke stress, and a J2 return.
 * @ingroup vecmat_extras
 *
 * Right Cauchy–Green `C = F^T F`, Green–Lagrange `E = 1/2(C - I)`,
 * Almansi `e = 1/2(I - b^-1)` with `b = F F^T`, and logarithmic
 * strain from the stretches of the right stretch `U`. Strain measures
 * return `matrix3`. Isotropic Hooke maps a Voigt-6 strain to stress.
 * The J2 return maps that trial stress onto the von Mises surface.
 */

#include "vecmat/types.h"
#include "vecmat/abi.h"
#include "vecmat/sym3.h"

/**
 * @brief Right Cauchy–Green tensor `C = F^T F`.
 * @param F Deformation gradient.
 * @return `C`. Identity if `F` is NULL.
 */
VEC_API matrix3 vm_strain_cauchy_green(const matrix3 *F);

/**
 * @brief Green–Lagrange strain `E = 1/2(C - I)`.
 *
 * A pure rotation yields the zero tensor.
 *
 * @param F Deformation gradient.
 * @return `E`. Zero if `F` is NULL.
 */
VEC_API matrix3 vm_strain_green_lagrange(const matrix3 *F);

/**
 * @brief Almansi (Eulerian) strain `e = 1/2(I - b^-1)`, `b = F F^T`.
 *
 * @param e Output strain. Untouched on failure.
 * @param F Deformation gradient.
 *
 * @return false if `F` is NULL or `b` is singular.
 */
VEC_API bool vm_strain_almansi(matrix3 *e, const matrix3 *F);

/**
 * @brief Logarithmic strain `ln(U)` from a symmetric positive-definite `U`.
 *
 * Spectral: `U = Q diag(lambda) Q^T` gives
 * `ln(U) = Q diag(ln lambda) Q^T`.
 * For `U = lambda I` the result is `ln(lambda) I`.
 *
 * @param log_e Output logarithmic strain.
 * @param U Right stretch (symmetric positive definite).
 *
 * @return false if `U` is NULL or any stretch is non-positive.
 */
VEC_API bool vm_strain_logarithmic(matrix3 *log_e, const matrix3 *U);

/**
 * @brief Logarithmic strain of the right stretch of `F`.
 *
 * Calls `mat3_polar`. Fails when polar fails (reflection, non-positive stretch).
 *
 * @param log_e Output logarithmic strain.
 * @param F Deformation gradient.
 *
 * @return false on polar failure or non-positive stretches.
 */
VEC_API bool vm_strain_logarithmic_from_grad(matrix3 *log_e, const matrix3 *F);

/**
 * @brief Quaternion from a proper rotation matrix.
 *
 * Reuses `quat_from_mat3`. Rejects improper matrices (`det <= 0`).
 *
 * @param q Output quaternion.
 * @param R Rotation matrix.
 *
 * @return false if `R` is NULL or improper.
 */
VEC_API bool vm_strain_rotation_to_quat(quaternion *q, const matrix3 *R);

/**
 * @brief Isotropic Hooke stress `sigma = lambda (tr epsilon) I + 2 mu epsilon`.
 *
 * `eps` is Voigt-6 strain with tensor shear. `lambda` and `mu` are the
 * Lamé parameters. `vm_hydro_viscous` applies the same combination to a
 * strain rate.
 *
 * @param eps Voigt-6 strain.
 * @param lambda First Lamé parameter.
 * @param mu Shear modulus.
 *
 * @return Cauchy stress as Voigt-6. Zero if `eps` is NULL.
 */
VEC_API vm_sym3 vm_hooke_isotropic(const vm_sym3 *eps, vm_float_t lambda, vm_float_t mu);

/**
 * @brief J2 radial return of isotropic Hooke trial stress.
 *
 * Trial stress is `vm_hooke_isotropic`. The von Mises equivalent is
 * `q = sqrt(3 J_2)`. When `q <= sigma_Y` the trial stress is
 * returned. Otherwise the deviator is scaled onto the yield surface and
 * the hydrostatic part is kept. Perfect plasticity: no hardening and no
 * plastic-strain state. `eps` is Voigt-6 strain with tensor shear.
 *
 * @param eps Voigt-6 strain.
 * @param lambda First Lamé parameter.
 * @param mu Shear modulus. Must be positive.
 * @param yield Yield stress `sigma_Y`. Must be positive.
 *
 * @return Returned Cauchy stress as Voigt-6. Zero if `eps` is NULL, or if
 * `mu` or `yield` is not positive.
 */
VEC_API vm_sym3 vm_j2_return(const vm_sym3 *eps, vm_float_t lambda,
                             vm_float_t mu, vm_float_t yield);

#endif /* VECMAT_STRAIN_H */
